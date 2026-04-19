"""PyTorch datasets for multimodal deforestation training and inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from rasterio.windows import Window
from torch.utils.data import Dataset

from .config import DataConfig
from .raster import (
    ReferenceGrid,
    first_existing,
    grid_from_raster,
    raster_shape,
    read_reprojected,
    read_window,
    window_for_patch,
)
from .weak_labels import LabelBundle, WeakLabelBuilder


@dataclass(frozen=True)
class TileWindow:
    tile_id: str
    year: int
    window: Window
    reference_path: Path


def load_tile_ids(root: Path, split: str) -> list[str]:
    """Load tile identifiers from metadata, falling back to modality folders."""

    metadata_path = root / "metadata" / f"{split}_tiles.geojson"
    if metadata_path.exists():
        with open(metadata_path) as f:
            data = json.load(f)
        return [feature["properties"]["name"] for feature in data["features"]]

    s2_dir = root / "sentinel-2" / split
    return sorted(path.name.replace("__s2_l2a", "") for path in s2_dir.glob("*__s2_l2a"))


class DeforestationDataset(Dataset):
    """Random patch dataset for the challenge data layout.

    Returned tensors:

    - ``aef``: ``C_aef x H x W``
    - ``temporal``: ``12 x C_time x H x W``
    - ``year_target`` / ``year_weight``: ``1 x H x W``
    - ``month_target``: ``12 x H x W``
    - ``month_weight``: ``1 x H x W``
    """

    def __init__(self, config: DataConfig, training: bool = True) -> None:
        self.config = config
        self.root = Path(config.root)
        self.training = training and config.split == "train"
        self.tile_ids = load_tile_ids(self.root, config.split)
        self.samples: list[tuple[str, int, int]] = []
        repeats = config.patches_per_tile_year if self.training else 1
        for tile_id in self.tile_ids:
            for year in config.years:
                for repeat in range(repeats):
                    self.samples.append((tile_id, year, repeat))

        self.label_builder = WeakLabelBuilder(
            root=self.root,
            label_smoothing=config.label_smoothing,
            conflict_threshold=config.conflict_threshold,
            low_agreement_weight=config.low_agreement_weight,
        )
        self.s1_feature_channels = self._infer_s1_feature_channels()
        base_temporal = 12 + self.s1_feature_channels
        self.temporal_channels = base_temporal * (2 if config.include_temporal_deltas else 1)
        self.aef_channels = config.aef_channels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        tile_id, year, repeat = self.samples[index]
        rng = np.random.default_rng(self.config.seed + index + repeat * 7919)
        reference_path = self._reference_s2_path(tile_id, year)
        if reference_path is None:
            raise FileNotFoundError(f"No Sentinel-2 raster found for tile {tile_id}, year {year}")

        height, width = raster_shape(reference_path)
        window = window_for_patch(height, width, self.config.patch_size, rng)
        grid = grid_from_raster(reference_path, window)

        aef = self._read_aef_context(tile_id, year, grid)
        temporal = self._read_temporal(tile_id, year, grid, window)
        labels = self._read_labels(tile_id, year, grid)

        return {
            "aef": torch.from_numpy(aef),
            "temporal": torch.from_numpy(temporal),
            "year_target": torch.from_numpy(labels.year_target),
            "year_weight": torch.from_numpy(labels.year_weight),
            "month_target": torch.from_numpy(labels.month_target),
            "month_weight": torch.from_numpy(labels.month_weight),
            "teacher_stack": torch.from_numpy(labels.teacher_stack),
            "tile_id": tile_id,
            "year": year,
            "window": (int(window.col_off), int(window.row_off), int(window.width), int(window.height)),
            "reference_path": str(reference_path),
        }

    def _reference_s2_path(self, tile_id: str, year: int) -> Path | None:
        folder = self.root / "sentinel-2" / self.config.split / f"{tile_id}__s2_l2a"
        candidates = [
            folder / f"{tile_id}__s2_l2a_{year}_{month}.tif"
            for month in range(1, 13)
        ]
        found = first_existing(candidates)
        if found is not None:
            return found
        return next(iter(sorted(folder.glob("*.tif"))), None)

    def _s2_path(self, tile_id: str, year: int, month: int) -> Path | None:
        path = (
            self.root
            / "sentinel-2"
            / self.config.split
            / f"{tile_id}__s2_l2a"
            / f"{tile_id}__s2_l2a_{year}_{month}.tif"
        )
        return path if path.exists() else None

    def _s1_paths(self, tile_id: str, year: int, month: int) -> list[Path]:
        folder = self.root / "sentinel-1" / self.config.split / f"{tile_id}__s1_rtc"
        pattern = f"{tile_id}__s1_rtc_{year}_{month}_*.tif"
        return sorted(folder.glob(pattern))

    def _aef_path(self, tile_id: str, year: int) -> Path | None:
        path = self.root / "aef-embeddings" / self.config.split / f"{tile_id}_{year}.tiff"
        return path if path.exists() else None

    def _read_aef_context(self, tile_id: str, year: int, grid: ReferenceGrid) -> np.ndarray:
        current_path = self._aef_path(tile_id, year)
        arrays = []
        for context_year in (year - 1, year, year + 1):
            path = self._aef_path(tile_id, context_year) or current_path
            arr = read_reprojected(
                path,
                grid,
                indexes=list(range(1, 65)),
                resampling=Resampling.bilinear,
                expected_channels=64,
            )
            arrays.append(arr.astype("float32", copy=False))
        if self.config.include_aef_deltas:
            arrays.extend([arrays[1] - arrays[0], arrays[2] - arrays[1]])
        return np.concatenate(arrays, axis=0).astype("float32")

    def _read_temporal(
        self,
        tile_id: str,
        year: int,
        grid: ReferenceGrid,
        window: Window,
    ) -> np.ndarray:
        frames = []
        for month in range(1, 13):
            s2 = self._read_s2_month(tile_id, year, month, window)
            s1 = self._read_s1_month(tile_id, year, month, grid)
            frames.append(np.concatenate([s2, s1], axis=0))

        temporal = np.stack(frames, axis=0).astype("float32")
        if self.config.include_temporal_deltas:
            deltas = np.zeros_like(temporal)
            deltas[1:] = temporal[1:] - temporal[:-1]
            temporal = np.concatenate([temporal, deltas], axis=1)
        return temporal

    def _read_s2_month(self, tile_id: str, year: int, month: int, window: Window) -> np.ndarray:
        path = self._s2_path(tile_id, year, month)
        data = read_window(
            path,
            window=window,
            indexes=list(range(1, 13)),
            fill_value=0.0,
            expected_channels=12,
        )
        data = np.clip(data / 10000.0, 0.0, 1.0)
        return data.astype("float32", copy=False)

    def _read_s1_month(self, tile_id: str, year: int, month: int, grid: ReferenceGrid) -> np.ndarray:
        paths = self._s1_paths(tile_id, year, month)
        if not paths:
            return np.zeros((self.s1_feature_channels, grid.height, grid.width), dtype="float32")

        orbit_arrays = [
            read_reprojected(path, grid, indexes=None, resampling=Resampling.bilinear)
            for path in paths
        ]
        data = np.mean(np.stack(orbit_arrays, axis=0), axis=0).astype("float32")
        features = self._s1_to_features(data)
        if features.shape[0] < self.s1_feature_channels:
            pad = np.zeros(
                (self.s1_feature_channels - features.shape[0], grid.height, grid.width),
                dtype="float32",
            )
            features = np.concatenate([features, pad], axis=0)
        return features[: self.s1_feature_channels]

    @staticmethod
    def _s1_to_features(data: np.ndarray) -> np.ndarray:
        data = np.nan_to_num(data.astype("float32", copy=False), nan=0.0)
        if data.size and float(np.nanmin(data)) < 0.0:
            data = np.clip((data + 30.0) / 35.0, 0.0, 1.0)
        else:
            data = np.clip(np.log1p(np.maximum(data, 0.0)) / 5.0, 0.0, 1.0)

        if data.shape[0] >= 2:
            vv = data[0:1]
            vh = data[1:2]
            ratio = vv / np.maximum(vh, 1e-3)
            ratio = np.clip(ratio / 5.0, 0.0, 1.0)
            return np.concatenate([vv, vh, ratio], axis=0).astype("float32")
        return data[:1].astype("float32")

    def _read_labels(self, tile_id: str, year: int, grid: ReferenceGrid) -> LabelBundle:
        if self.training:
            return self.label_builder.build(tile_id, year, grid)

        zeros_year = np.zeros((1, grid.height, grid.width), dtype="float32")
        zeros_month = np.zeros((12, grid.height, grid.width), dtype="float32")
        zeros_teacher = np.zeros((3, grid.height, grid.width), dtype="float32")
        return LabelBundle(zeros_year, zeros_year, zeros_month, zeros_year, zeros_teacher)

    def _infer_s1_feature_channels(self) -> int:
        s1_root = self.root / "sentinel-1" / self.config.split
        first_file = next(iter(sorted(s1_root.glob("*__s1_rtc/*.tif"))), None)
        if first_file is None:
            return 1
        with rasterio.open(first_file) as src:
            return 3 if src.count >= 2 else 1


class TileInferenceDataset(Dataset):
    """Deterministic sliding-window dataset for one or more full tiles."""

    def __init__(self, config: DataConfig, stride: int | None = None) -> None:
        self.patch_dataset = DeforestationDataset(config, training=False)
        self.config = config
        self.stride = stride or config.patch_size
        self.windows = self._build_windows()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.windows[index]
        grid = grid_from_raster(item.reference_path, item.window)
        aef = self.patch_dataset._read_aef_context(item.tile_id, item.year, grid)
        temporal = self.patch_dataset._read_temporal(item.tile_id, item.year, grid, item.window)
        return {
            "aef": torch.from_numpy(aef),
            "temporal": torch.from_numpy(temporal),
            "tile_id": item.tile_id,
            "year": item.year,
            "window": (
                int(item.window.col_off),
                int(item.window.row_off),
                int(item.window.width),
                int(item.window.height),
            ),
            "reference_path": str(item.reference_path),
        }

    def _build_windows(self) -> list[TileWindow]:
        windows: list[TileWindow] = []
        for tile_id in self.patch_dataset.tile_ids:
            for year in self.config.years:
                reference = self.patch_dataset._reference_s2_path(tile_id, year)
                if reference is None:
                    continue
                height, width = raster_shape(reference)
                patch = self.config.patch_size
                row_starts = _window_starts(height, patch, self.stride)
                col_starts = _window_starts(width, patch, self.stride)
                for row in row_starts:
                    for col in col_starts:
                        h = min(patch, height - row)
                        w = min(patch, width - col)
                        windows.append(TileWindow(tile_id, year, Window(col, row, w, h), reference))
        return windows


def _window_starts(size: int, patch: int, stride: int) -> list[int]:
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, stride))
    if starts[-1] != size - patch:
        starts.append(size - patch)
    return starts
