"""PyTorch datasets for multimodal patch classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rasterio.enums import Resampling
from torch.utils.data import Dataset

from .config import DataConfig, ModelConfig
from .labels import PseudoLabelBuilder
from .raster import (
    RasterGrid,
    aef_path,
    center_window,
    full_grid,
    load_tile_ids,
    read_reprojected,
    read_window,
    reference_s2_path,
    s1_paths,
    s2_path,
    valid_fraction,
    window_grid,
)


@dataclass(frozen=True)
class PatchSample:
    tile_id: str
    year: int
    row: int
    col: int
    label: float = 0.0
    pseudo_score: float = 0.0
    sample_weight: float = 1.0
    reference_path: str = ""


class PatchReader:
    """Read aligned S1, S2, and AEF patches around one center pixel."""

    def __init__(self, root: str | Path, split: str, data: DataConfig, model: ModelConfig) -> None:
        self.root = Path(root)
        self.split = split
        self.patch_size = int(data.patch_size)
        self.min_valid_fraction = float(data.min_valid_fraction)
        self.s1_channels = int(model.s1_channels)
        self.s2_channels = int(model.s2_channels)
        self.aef_channels = int(model.aef_channels)

    def read(
        self,
        sample: PatchSample,
        rng: np.random.Generator | None = None,
        augment: bool = False,
    ) -> dict[str, object]:
        reference = Path(sample.reference_path) if sample.reference_path else reference_s2_path(
            self.root, self.split, sample.tile_id, sample.year
        )
        if reference is None:
            raise FileNotFoundError(f"No Sentinel-2 reference for tile={sample.tile_id}, year={sample.year}")

        window = center_window(sample.row, sample.col, self.patch_size)
        grid = window_grid(reference, window)

        s2, s2_mask = self._read_s2_sequence(sample, window)
        s1, s1_mask = self._read_s1_sequence(sample, grid)
        aef = self._read_aef(sample, grid)

        if augment and rng is not None:
            s1, s2, aef = self._augment(rng, s1, s2, aef)

        return {
            "s1": torch.from_numpy(np.ascontiguousarray(s1)),
            "s2": torch.from_numpy(np.ascontiguousarray(s2)),
            "aef": torch.from_numpy(np.ascontiguousarray(aef)),
            "s1_mask": torch.from_numpy(s1_mask.astype("float32")),
            "s2_mask": torch.from_numpy(s2_mask.astype("float32")),
            "label": torch.tensor(sample.label, dtype=torch.float32),
            "pseudo_score": torch.tensor(sample.pseudo_score, dtype=torch.float32),
            "sample_weight": torch.tensor(sample.sample_weight, dtype=torch.float32),
            "tile_id": sample.tile_id,
            "year": sample.year,
            "row": sample.row,
            "col": sample.col,
        }

    def _read_s2_sequence(self, sample: PatchSample, window) -> tuple[np.ndarray, np.ndarray]:
        frames: list[np.ndarray] = []
        mask = np.zeros(12, dtype="float32")
        indexes = list(range(1, self.s2_channels + 1))
        for month in range(1, 13):
            path = s2_path(self.root, self.split, sample.tile_id, sample.year, month)
            data = read_window(path, window, indexes, self.s2_channels, fill_value=0.0)
            is_valid = valid_fraction(data, nodata_zero=True) >= self.min_valid_fraction
            if is_valid:
                data = np.clip(data / 10000.0, 0.0, 1.0)
                data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0)
                mask[month - 1] = 1.0
            else:
                data = np.zeros_like(data, dtype="float32")
            frames.append(data.astype("float32", copy=False))
        return np.stack(frames, axis=0).astype("float32"), mask

    def _read_s1_sequence(self, sample: PatchSample, grid: RasterGrid) -> tuple[np.ndarray, np.ndarray]:
        frames: list[np.ndarray] = []
        mask = np.zeros(12, dtype="float32")
        for month in range(1, 13):
            paths = s1_paths(self.root, self.split, sample.tile_id, sample.year, month)
            if not paths:
                frames.append(np.zeros((self.s1_channels, grid.height, grid.width), dtype="float32"))
                continue

            arrays = [
                read_reprojected(path, grid, list(range(1, self.s1_channels + 1)), self.s1_channels, Resampling.bilinear, fill_value=np.nan)
                for path in paths
            ]
            stack = np.stack(arrays, axis=0).astype("float32")
            finite = np.isfinite(stack)
            counts = finite.sum(axis=0)
            summed = np.where(finite, stack, 0.0).sum(axis=0)
            data = np.divide(summed, counts, out=np.full_like(summed, np.nan), where=counts > 0)
            is_valid = valid_fraction(data, nodata_zero=False) >= self.min_valid_fraction
            if is_valid:
                data = self._normalise_s1(data)
                mask[month - 1] = 1.0
            else:
                data = np.zeros((self.s1_channels, grid.height, grid.width), dtype="float32")
            frames.append(data.astype("float32", copy=False))
        return np.stack(frames, axis=0).astype("float32"), mask

    def _read_aef(self, sample: PatchSample, grid: RasterGrid) -> np.ndarray:
        path = aef_path(self.root, self.split, sample.tile_id, sample.year)
        data = read_reprojected(
            path,
            grid,
            list(range(1, self.aef_channels + 1)),
            self.aef_channels,
            Resampling.bilinear,
            fill_value=np.nan,
        )
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(data, -5.0, 5.0).astype("float32", copy=False)

    @staticmethod
    def _normalise_s1(data: np.ndarray) -> np.ndarray:
        data = data.astype("float32", copy=False)
        positive = data > 0
        if positive.any():
            db = np.full_like(data, np.nan, dtype="float32")
            db[positive] = 10.0 * np.log10(np.maximum(data[positive], 1e-6))
            scaled = (db + 25.0) / 30.0
        else:
            scaled = (data + 30.0) / 35.0
        return np.nan_to_num(np.clip(scaled, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0).astype("float32")

    @staticmethod
    def _augment(
        rng: np.random.Generator,
        s1: np.ndarray,
        s2: np.ndarray,
        aef: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if rng.random() < 0.5:
            s1 = np.flip(s1, axis=-1)
            s2 = np.flip(s2, axis=-1)
            aef = np.flip(aef, axis=-1)
        if rng.random() < 0.5:
            s1 = np.flip(s1, axis=-2)
            s2 = np.flip(s2, axis=-2)
            aef = np.flip(aef, axis=-2)
        k = int(rng.integers(0, 4))
        if k:
            s1 = np.rot90(s1, k=k, axes=(-2, -1))
            s2 = np.rot90(s2, k=k, axes=(-2, -1))
            aef = np.rot90(aef, k=k, axes=(-2, -1))
        return s1.copy(), s2.copy(), aef.copy()


class PseudoLabelPatchDataset(Dataset):
    """High-confidence pseudo-labeled center-pixel patch dataset."""

    def __init__(
        self,
        data: DataConfig,
        model: ModelConfig,
        tile_ids: list[str] | None = None,
        training: bool = True,
        max_samples: int | None = None,
    ) -> None:
        self.data = data
        self.model = model
        self.root = Path(data.root)
        self.training = training
        self.tile_ids = tile_ids or load_tile_ids(self.root, data.split)
        if data.max_tiles is not None:
            self.tile_ids = self.tile_ids[: data.max_tiles]
        self.reader = PatchReader(self.root, data.split, data, model)
        self.max_samples = max_samples
        self.current_epoch = 0
        self.base_samples = self._build_samples()
        self.positive_samples = [sample for sample in self.base_samples if sample.label >= 0.5]
        self.negative_samples = [sample for sample in self.base_samples if sample.label < 0.5]
        if self.training:
            self.samples: list[PatchSample] = []
            self.set_epoch(0)
        else:
            self.samples = self._limit_sample_list(
                np.random.default_rng(self.data.seed + 99991),
                self.base_samples,
                self.max_samples,
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        rng = np.random.default_rng(self.data.seed + self.current_epoch * 100003 + index * 104729) if self.training else None
        augment = bool(self.training and sample.label >= 0.5)
        return self.reader.read(sample, rng=rng, augment=augment)

    def class_counts(self) -> tuple[int, int]:
        labels = np.asarray([sample.label for sample in self.samples], dtype=np.float32)
        pos = int((labels >= 0.5).sum())
        neg = int((labels < 0.5).sum())
        return pos, neg

    def base_class_counts(self) -> tuple[int, int]:
        labels = np.asarray([sample.label for sample in self.base_samples], dtype=np.float32)
        pos = int((labels >= 0.5).sum())
        neg = int((labels < 0.5).sum())
        return pos, neg

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)
        if not self.training:
            return

        rng = np.random.default_rng(self.data.seed + self.current_epoch * 100003 + 17)
        if not self.positive_samples or not self.negative_samples:
            self.samples = self._limit_sample_list(rng, self.base_samples, self.max_samples)
            return

        target_pos = max(1, int(round(len(self.positive_samples) * float(self.data.positive_oversample_factor))))
        pos_indices = self._positive_repeat_indices(rng, len(self.positive_samples), target_pos)
        neg_indices = rng.choice(
            len(self.negative_samples),
            size=target_pos,
            replace=len(self.negative_samples) < target_pos,
        )
        positives = [self.positive_samples[int(idx)] for idx in pos_indices]
        negatives = [self.negative_samples[int(idx)] for idx in neg_indices]
        self.samples = self._limit_balanced_epoch_samples(rng, positives, negatives, self.max_samples)
        rng.shuffle(self.samples)

    def _build_samples(self) -> list[PatchSample]:
        rng = np.random.default_rng(self.data.seed + (0 if self.training else 99991))
        stride = self.data.train_stride if self.training else self.data.val_stride
        margin = self.data.patch_size // 2
        label_builder = PseudoLabelBuilder(
            self.root,
            tau_pos=self.data.tau_pos,
            tau_neg=self.data.tau_neg,
            weak_pos_threshold=self.data.weak_pos_threshold,
            weak_neg_threshold=self.data.weak_neg_threshold,
            min_sample_weight=self.data.min_sample_weight,
        )
        samples: list[PatchSample] = []

        for tile_id in self.tile_ids:
            for year in self.data.years:
                reference = reference_s2_path(self.root, self.data.split, tile_id, int(year))
                if reference is None:
                    continue
                aef = aef_path(self.root, self.data.split, tile_id, int(year))
                if aef is None:
                    continue

                grid = full_grid(reference)
                pseudo = label_builder.build(tile_id, int(year), grid)
                usable = pseudo.train_mask.copy()
                usable[:margin, :] = False
                usable[-margin:, :] = False
                usable[:, :margin] = False
                usable[:, -margin:] = False

                if self.data.filter_aef_nan:
                    aef_center = read_reprojected(aef, grid, 1, 1, Resampling.bilinear, fill_value=np.nan)[0]
                    usable &= np.isfinite(aef_center)

                rows, cols = np.where(usable)
                if stride > 1:
                    keep = ((rows - margin) % stride == 0) & ((cols - margin) % stride == 0)
                    rows, cols = rows[keep], cols[keep]

                labels = pseudo.label[rows, cols]
                scores = pseudo.score[rows, cols]
                weights = pseudo.sample_weight[rows, cols]
                pos_idx = np.where(labels >= 0.5)[0]
                neg_idx = np.where(labels < 0.5)[0]

                pos_idx = self._limit_indices(rng, pos_idx, self.data.max_pos_per_tile_year)
                neg_idx = self._limit_indices(rng, neg_idx, self.data.max_neg_per_tile_year)
                chosen = np.concatenate([pos_idx, neg_idx])
                rng.shuffle(chosen)

                for idx in chosen:
                    samples.append(
                        PatchSample(
                            tile_id=tile_id,
                            year=int(year),
                            row=int(rows[idx]),
                            col=int(cols[idx]),
                            label=float(labels[idx]),
                            pseudo_score=float(scores[idx]),
                            sample_weight=float(weights[idx]),
                            reference_path=str(reference),
                        )
                    )

        return samples

    @staticmethod
    def _limit_indices(
        rng: np.random.Generator,
        indices: np.ndarray,
        limit: int | None,
    ) -> np.ndarray:
        if limit is None or len(indices) <= limit:
            return indices
        return rng.choice(indices, size=limit, replace=False)

    @staticmethod
    def _positive_repeat_indices(
        rng: np.random.Generator,
        count: int,
        target: int,
    ) -> np.ndarray:
        repeats = target // count
        remainder = target % count
        parts = []
        if repeats:
            parts.append(np.tile(np.arange(count), repeats))
        if remainder:
            parts.append(rng.choice(count, size=remainder, replace=False))
        indices = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        rng.shuffle(indices)
        return indices

    @staticmethod
    def _limit_sample_list(
        rng: np.random.Generator,
        samples: list[PatchSample],
        limit: int | None,
    ) -> list[PatchSample]:
        if limit is None or len(samples) <= limit:
            return list(samples)
        chosen = rng.choice(len(samples), size=limit, replace=False)
        return [samples[int(idx)] for idx in chosen]

    @staticmethod
    def _limit_balanced_epoch_samples(
        rng: np.random.Generator,
        positives: list[PatchSample],
        negatives: list[PatchSample],
        limit: int | None,
    ) -> list[PatchSample]:
        if limit is None or len(positives) + len(negatives) <= limit:
            return positives + negatives
        per_class = max(1, limit // 2)
        pos_count = min(per_class, len(positives))
        neg_count = min(per_class, len(negatives))
        pos_idx = rng.choice(len(positives), size=pos_count, replace=False)
        neg_idx = rng.choice(len(negatives), size=neg_count, replace=False)
        limited = [positives[int(idx)] for idx in pos_idx] + [negatives[int(idx)] for idx in neg_idx]
        if len(limited) < limit:
            remaining = positives + negatives
            extra_count = min(limit - len(limited), len(remaining))
            extra_idx = rng.choice(len(remaining), size=extra_count, replace=False)
            limited.extend(remaining[int(idx)] for idx in extra_idx)
        return limited


class InferencePatchDataset(Dataset):
    """Sliding-center dataset for writing full-tile probability rasters."""

    def __init__(
        self,
        data: DataConfig,
        model: ModelConfig,
        split: str,
        year: int,
        stride: int,
        tile_ids: list[str] | None = None,
    ) -> None:
        self.data = data
        self.model = model
        self.root = Path(data.root)
        self.split = split
        self.year = int(year)
        self.stride = int(stride)
        self.tile_ids = tile_ids or load_tile_ids(self.root, split)
        if data.max_tiles is not None:
            self.tile_ids = self.tile_ids[: data.max_tiles]
        self.reader = PatchReader(self.root, split, data, model)
        self.samples = self._build_samples()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.reader.read(self.samples[index], rng=None)

    def _build_samples(self) -> list[PatchSample]:
        samples: list[PatchSample] = []
        margin = self.data.patch_size // 2
        for tile_id in self.tile_ids:
            reference = reference_s2_path(self.root, self.split, tile_id, self.year)
            if reference is None:
                continue
            grid = full_grid(reference)
            for row in range(margin, grid.height - margin, self.stride):
                for col in range(margin, grid.width - margin, self.stride):
                    samples.append(
                        PatchSample(
                            tile_id=tile_id,
                            year=self.year,
                            row=row,
                            col=col,
                            reference_path=str(reference),
                        )
                    )
        return samples
