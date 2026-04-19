"""Weak-label decoding and consistency distillation targets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from rasterio.enums import Resampling

from .raster import ReferenceGrid, read_reprojected


@dataclass(frozen=True)
class TeacherLabel:
    """One weak teacher projected onto the sample grid."""

    name: str
    prob: np.ndarray
    month: np.ndarray
    valid: np.ndarray
    reliability: float


@dataclass(frozen=True)
class LabelBundle:
    """Targets consumed by the training loss."""

    year_target: np.ndarray
    year_weight: np.ndarray
    month_target: np.ndarray
    month_weight: np.ndarray
    teacher_stack: np.ndarray


def _decode_day_offset(values: np.ndarray, base: date) -> tuple[np.ndarray, np.ndarray]:
    """Decode one-based day offsets into Gregorian year and month arrays."""

    clean = np.maximum(values.astype("int32", copy=False), 0)
    dates = np.datetime64(base) + clean.astype("timedelta64[D]")
    years = dates.astype("datetime64[Y]").astype("int32") + 1970
    months = dates.astype("datetime64[M]").astype("int32") % 12 + 1
    return years, months


def _smooth_binary(target: np.ndarray, smoothing: float) -> np.ndarray:
    if smoothing <= 0:
        return target.astype("float32", copy=False)
    return (target * (1.0 - smoothing) + 0.5 * smoothing).astype("float32")


class WeakLabelBuilder:
    """Build soft yearly and monthly targets from GLAD-S2, GLAD-L, and RADD.

    The three products are treated as noisy teachers. Agreement controls the
    per-pixel loss weight, while severe conflicts are masked from supervised
    losses and left to consistency regularisation.
    """

    def __init__(
        self,
        root: Path,
        label_smoothing: float = 0.05,
        conflict_threshold: float = 0.55,
        low_agreement_weight: float = 0.25,
    ) -> None:
        self.root = Path(root)
        self.label_smoothing = label_smoothing
        self.conflict_threshold = conflict_threshold
        self.low_agreement_weight = low_agreement_weight

    def build(self, tile_id: str, year: int, grid: ReferenceGrid) -> LabelBundle:
        teachers = [
            self._glads2(tile_id, year, grid),
            self._gladl(tile_id, year, grid),
            self._radd(tile_id, year, grid),
        ]
        return self._combine(teachers)

    def _glads2(self, tile_id: str, year: int, grid: ReferenceGrid) -> TeacherLabel:
        label_dir = self.root / "labels" / "train" / "glads2"
        alert_path = label_dir / f"glads2_{tile_id}_alert.tif"
        date_path = label_dir / f"glads2_{tile_id}_alertDate.tif"
        exists = alert_path.exists() and date_path.exists()
        alert = read_reprojected(
            alert_path if exists else None,
            grid,
            indexes=1,
            resampling=Resampling.nearest,
            expected_channels=1,
        )[0].astype("int16")
        alert_date = read_reprojected(
            date_path if exists else None,
            grid,
            indexes=1,
            resampling=Resampling.nearest,
            expected_channels=1,
        )[0].astype("int32")

        decoded_year, decoded_month = _decode_day_offset(alert_date, date(2018, 12, 31))
        in_year = (alert_date > 0) & (decoded_year == year)
        prob = np.zeros_like(alert, dtype="float32")
        prob[(alert == 1) & in_year] = 0.55
        prob[(alert == 2) & in_year] = 0.65
        prob[(alert == 3) & in_year] = 0.80
        prob[(alert >= 4) & in_year] = 0.95
        month = np.where(in_year, decoded_month, 0).astype("int16")
        valid = np.full_like(prob, exists, dtype=bool)
        return TeacherLabel("glads2", prob, month, valid, reliability=0.90)

    def _gladl(self, tile_id: str, year: int, grid: ReferenceGrid) -> TeacherLabel:
        suffix = f"{year % 100:02d}"
        label_dir = self.root / "labels" / "train" / "gladl"
        alert_path = label_dir / f"gladl_{tile_id}_alert{suffix}.tif"
        date_path = label_dir / f"gladl_{tile_id}_alertDate{suffix}.tif"
        exists = alert_path.exists() and date_path.exists()
        alert = read_reprojected(
            alert_path if exists else None,
            grid,
            indexes=1,
            resampling=Resampling.nearest,
            expected_channels=1,
        )[0].astype("int16")
        alert_date = read_reprojected(
            date_path if exists else None,
            grid,
            indexes=1,
            resampling=Resampling.nearest,
            expected_channels=1,
        )[0].astype("int32")

        in_year = alert_date > 0
        prob = np.zeros_like(alert, dtype="float32")
        prob[(alert == 2) & in_year] = 0.70
        prob[(alert >= 3) & in_year] = 0.90
        # GLAD-L date is day-of-year within the file year.
        month_edges = np.array([31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366])
        month = np.searchsorted(month_edges, np.clip(alert_date, 1, 366), side="left") + 1
        month = np.where(in_year, np.clip(month, 1, 12), 0).astype("int16")
        valid = np.full_like(prob, exists, dtype=bool)
        return TeacherLabel("gladl", prob, month, valid, reliability=0.80)

    def _radd(self, tile_id: str, year: int, grid: ReferenceGrid) -> TeacherLabel:
        label_dir = self.root / "labels" / "train" / "radd"
        label_path = label_dir / f"radd_{tile_id}_labels.tif"
        exists = label_path.exists()
        raw = read_reprojected(
            label_path if exists else None,
            grid,
            indexes=1,
            resampling=Resampling.nearest,
            expected_channels=1,
        )[0].astype("int32")

        confidence = raw // 10000
        day_offset = raw % 10000
        decoded_year, decoded_month = _decode_day_offset(day_offset, date(2014, 12, 31))
        in_year = (raw > 0) & (decoded_year == year)
        prob = np.zeros_like(raw, dtype="float32")
        prob[(confidence == 2) & in_year] = 0.75
        prob[(confidence >= 3) & in_year] = 0.95
        month = np.where(in_year, decoded_month, 0).astype("int16")
        valid = np.full_like(prob, exists, dtype=bool)
        return TeacherLabel("radd", prob, month, valid, reliability=1.00)

    def _combine(self, teachers: list[TeacherLabel]) -> LabelBundle:
        probs = np.stack([teacher.prob for teacher in teachers], axis=0).astype("float32")
        valid = np.stack([teacher.valid for teacher in teachers], axis=0)
        reliabilities = np.asarray([teacher.reliability for teacher in teachers], dtype="float32")
        rel = reliabilities[:, None, None] * valid.astype("float32")
        denom = np.maximum(rel.sum(axis=0), 1e-6)

        mean = (probs * rel).sum(axis=0) / denom
        max_prob = np.where(valid, probs, -np.inf).max(axis=0)
        min_prob = np.where(valid, probs, np.inf).min(axis=0)
        spread = np.where(np.isfinite(max_prob), max_prob - min_prob, 0.0)
        teacher_count = valid.sum(axis=0)

        positive_votes = ((probs >= 0.5) & valid).sum(axis=0)
        negative_votes = ((probs < 0.5) & valid).sum(axis=0)
        low_agreement = (spread > 0.25) & (teacher_count >= 2)
        hard_conflict = (
            (spread >= self.conflict_threshold)
            & (positive_votes > 0)
            & (negative_votes > 0)
            & (mean > 0.25)
            & (mean < 0.75)
        )

        year_weight = np.ones_like(mean, dtype="float32")
        year_weight[low_agreement] = self.low_agreement_weight
        year_weight[hard_conflict] = 0.0
        year_weight[teacher_count == 0] = 0.0

        year_target = _smooth_binary(mean, self.label_smoothing)
        month_target, month_weight = self._combine_months(teachers, rel, mean, hard_conflict)

        return LabelBundle(
            year_target=year_target[None].astype("float32"),
            year_weight=year_weight[None].astype("float32"),
            month_target=month_target.astype("float32"),
            month_weight=month_weight[None].astype("float32"),
            teacher_stack=probs.astype("float32"),
        )

    @staticmethod
    def _combine_months(
        teachers: list[TeacherLabel],
        rel: np.ndarray,
        mean: np.ndarray,
        hard_conflict: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        height, width = mean.shape
        month_target = np.zeros((12, height, width), dtype="float32")
        month_weight = np.zeros((height, width), dtype="float32")
        for teacher_idx, teacher in enumerate(teachers):
            month = teacher.month
            weight = teacher.prob * rel[teacher_idx]
            for month_idx in range(1, 13):
                month_target[month_idx - 1] += np.where(month == month_idx, weight, 0.0)

        denom = month_target.sum(axis=0, keepdims=True)
        valid_month = denom[0] > 1e-6
        month_target = np.divide(
            month_target,
            np.maximum(denom, 1e-6),
            out=np.zeros_like(month_target),
            where=denom > 1e-6,
        )
        month_weight[valid_month & (mean >= 0.25) & (~hard_conflict)] = 1.0
        return month_target, month_weight.astype("float32")
