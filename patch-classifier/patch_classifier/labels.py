"""Weak-label decoding and high-confidence pseudo-label fusion."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling

from .raster import RasterGrid, read_reprojected


@dataclass(frozen=True)
class PseudoLabelMap:
    score: np.ndarray
    label: np.ndarray
    train_mask: np.ndarray
    sample_weight: np.ndarray
    teacher_scores: np.ndarray


def _years_months_from_offsets(values: np.ndarray, base: date) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.maximum(values.astype("int32", copy=False), 0)
    dates = np.datetime64(base) + offsets.astype("timedelta64[D]")
    years = dates.astype("datetime64[Y]").astype("int32") + 1970
    months = dates.astype("datetime64[M]").astype("int32") % 12 + 1
    return years, months


class PseudoLabelBuilder:
    """Fuse GLAD-L, GLAD-S2, and RADD into task.md-style pseudo labels."""

    def __init__(
        self,
        root: str | Path,
        tau_pos: float = 0.75,
        tau_neg: float = 0.25,
        weak_pos_threshold: float = 0.5,
        weak_neg_threshold: float = 0.25,
        min_sample_weight: float = 0.25,
    ) -> None:
        self.root = Path(root)
        self.tau_pos = tau_pos
        self.tau_neg = tau_neg
        self.weak_pos_threshold = weak_pos_threshold
        self.weak_neg_threshold = weak_neg_threshold
        self.min_sample_weight = min_sample_weight

    def build(self, tile_id: str, year: int, grid: RasterGrid) -> PseudoLabelMap:
        glads2 = self._glads2_score(tile_id, year, grid)
        gladl = self._gladl_score(tile_id, year, grid)
        radd = self._radd_score(tile_id, year, grid)
        teacher_scores = np.stack([glads2, gladl, radd], axis=0).astype("float32")
        score = teacher_scores.mean(axis=0).astype("float32")
        train_mask = (score >= self.weak_pos_threshold) | (score <= self.weak_neg_threshold)
        label = (score >= 0.5).astype("float32")
        sample_weight = self._sample_weight(score, label, train_mask)
        return PseudoLabelMap(
            score=score,
            label=label,
            train_mask=train_mask,
            sample_weight=sample_weight,
            teacher_scores=teacher_scores,
        )

    def _sample_weight(self, score: np.ndarray, label: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
        weight = np.zeros_like(score, dtype="float32")
        min_weight = float(np.clip(self.min_sample_weight, 0.0, 1.0))

        pos = train_mask & (label >= 0.5)
        if self.tau_pos <= self.weak_pos_threshold:
            weight[pos] = 1.0
        else:
            pos_weight = min_weight + (1.0 - min_weight) * (
                (score - self.weak_pos_threshold) / (self.tau_pos - self.weak_pos_threshold)
            )
            weight[pos] = np.clip(pos_weight[pos], min_weight, 1.0)

        neg = train_mask & (label < 0.5)
        if self.weak_neg_threshold <= self.tau_neg:
            weight[neg] = 1.0
        else:
            neg_weight = min_weight + (1.0 - min_weight) * (
                (self.weak_neg_threshold - score) / (self.weak_neg_threshold - self.tau_neg)
            )
            weight[neg] = np.clip(neg_weight[neg], min_weight, 1.0)

        return weight.astype("float32")

    def _glads2_score(self, tile_id: str, year: int, grid: RasterGrid) -> np.ndarray:
        label_dir = self.root / "labels" / "train" / "glads2"
        alert_path = label_dir / f"glads2_{tile_id}_alert.tif"
        date_path = label_dir / f"glads2_{tile_id}_alertDate.tif"
        if not alert_path.exists() or not date_path.exists():
            return np.zeros((grid.height, grid.width), dtype="float32")

        alert = read_reprojected(alert_path, grid, 1, 1, Resampling.nearest, fill_value=0)[0].astype("int16")
        alert_date = read_reprojected(date_path, grid, 1, 1, Resampling.nearest, fill_value=0)[0].astype("int32")
        decoded_year, _ = _years_months_from_offsets(alert_date, date(2019, 1, 1))
        in_year = (alert_date > 0) & (decoded_year == year)

        # GLAD-S2 alert encoding: 0 no loss, 1 recent, 2 low, 3 medium, 4 high.
        score = np.zeros_like(alert, dtype="float32")
        score[in_year] = np.clip(alert[in_year], 0, 4) / 4.0
        return score

    def _gladl_score(self, tile_id: str, year: int, grid: RasterGrid) -> np.ndarray:
        suffix = f"{year % 100:02d}"
        label_dir = self.root / "labels" / "train" / "gladl"
        alert_path = label_dir / f"gladl_{tile_id}_alert{suffix}.tif"
        date_path = label_dir / f"gladl_{tile_id}_alertDate{suffix}.tif"
        if not alert_path.exists() or not date_path.exists():
            return np.zeros((grid.height, grid.width), dtype="float32")

        alert = read_reprojected(alert_path, grid, 1, 1, Resampling.nearest, fill_value=0)[0].astype("int16")
        alert_date = read_reprojected(date_path, grid, 1, 1, Resampling.nearest, fill_value=0)[0].astype("int32")
        in_year = alert_date > 0

        # GLAD-L alert encoding: 0 no loss, 2 probable, 3 confirmed.
        score = np.zeros_like(alert, dtype="float32")
        score[(alert == 2) & in_year] = 0.75
        score[(alert >= 3) & in_year] = 1.0
        return score

    def _radd_score(self, tile_id: str, year: int, grid: RasterGrid) -> np.ndarray:
        label_path = self.root / "labels" / "train" / "radd" / f"radd_{tile_id}_labels.tif"
        if not label_path.exists():
            return np.zeros((grid.height, grid.width), dtype="float32")

        raw = read_reprojected(label_path, grid, 1, 1, Resampling.nearest, fill_value=0)[0].astype("int32")
        confidence = raw // 10000
        day_offset = raw % 10000
        decoded_year, _ = _years_months_from_offsets(day_offset, date(2014, 12, 31))
        in_year = (raw > 0) & (decoded_year == year)

        # RADD leading digit: 2 low confidence, 3 high confidence.
        score = np.zeros_like(raw, dtype="float32")
        score[(confidence == 2) & in_year] = 0.75
        score[(confidence >= 3) & in_year] = 1.0
        return score
