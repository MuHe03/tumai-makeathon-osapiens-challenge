"""Raster IO helpers for the challenge data layout."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import Window, transform as window_transform


@dataclass(frozen=True)
class RasterGrid:
    transform: Affine
    crs: object
    width: int
    height: int


def load_tile_ids(root: str | Path, split: str) -> list[str]:
    root = Path(root)
    metadata = root / "metadata" / f"{split}_tiles.geojson"
    if metadata.exists():
        with metadata.open("r") as f:
            data = json.load(f)
        return [feature["properties"]["name"] for feature in data["features"]]

    s2_root = root / "sentinel-2" / split
    return sorted(path.name.replace("__s2_l2a", "") for path in s2_root.glob("*__s2_l2a"))


def reference_s2_path(root: str | Path, split: str, tile_id: str, year: int) -> Path | None:
    folder = Path(root) / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    for month in range(1, 13):
        path = folder / f"{tile_id}__s2_l2a_{year}_{month}.tif"
        if path.exists():
            return path
    return next(iter(sorted(folder.glob(f"{tile_id}__s2_l2a_*.tif"))), None)


def s2_path(root: str | Path, split: str, tile_id: str, year: int, month: int) -> Path | None:
    path = (
        Path(root)
        / "sentinel-2"
        / split
        / f"{tile_id}__s2_l2a"
        / f"{tile_id}__s2_l2a_{year}_{month}.tif"
    )
    return path if path.exists() else None


def s1_paths(root: str | Path, split: str, tile_id: str, year: int, month: int) -> list[Path]:
    folder = Path(root) / "sentinel-1" / split / f"{tile_id}__s1_rtc"
    return sorted(path for path in folder.glob(f"{tile_id}__s1_rtc_{year}_{month}_*.tif") if path.is_file())


def aef_path(root: str | Path, split: str, tile_id: str, year: int) -> Path | None:
    path = Path(root) / "aef-embeddings" / split / f"{tile_id}_{year}.tiff"
    return path if path.exists() else None


def full_grid(path: str | Path) -> RasterGrid:
    with rasterio.open(path) as src:
        return RasterGrid(transform=src.transform, crs=src.crs, width=src.width, height=src.height)


def window_grid(path: str | Path, window: Window) -> RasterGrid:
    with rasterio.open(path) as src:
        return RasterGrid(
            transform=window_transform(window, src.transform),
            crs=src.crs,
            width=int(window.width),
            height=int(window.height),
        )


def center_window(row: int, col: int, patch_size: int) -> Window:
    half = patch_size // 2
    return Window(col - half, row - half, patch_size, patch_size)


def read_window(
    path: str | Path | None,
    window: Window,
    indexes: Sequence[int] | int,
    expected_channels: int,
    fill_value: float = 0.0,
    dtype: str = "float32",
) -> np.ndarray:
    if path is None or not Path(path).exists():
        return np.full((expected_channels, int(window.height), int(window.width)), fill_value, dtype=dtype)

    with rasterio.open(path) as src:
        data = src.read(indexes=indexes, window=window, boundless=True, fill_value=fill_value).astype(dtype)
    if data.ndim == 2:
        data = data[None]
    if data.shape[0] != expected_channels:
        fixed = np.full((expected_channels, data.shape[-2], data.shape[-1]), fill_value, dtype=dtype)
        fixed[: min(expected_channels, data.shape[0])] = data[:expected_channels]
        data = fixed
    return data


def read_reprojected(
    path: str | Path | None,
    grid: RasterGrid,
    indexes: Sequence[int] | int | None,
    expected_channels: int,
    resampling: Resampling,
    fill_value: float = 0.0,
    dtype: str = "float32",
) -> np.ndarray:
    if path is None or not Path(path).exists():
        return np.full((expected_channels, grid.height, grid.width), fill_value, dtype=dtype)

    with rasterio.open(path) as src:
        if indexes is None:
            band_indexes = list(range(1, src.count + 1))
        elif isinstance(indexes, int):
            band_indexes = [indexes]
        else:
            band_indexes = list(indexes)

        dst = np.full((expected_channels, grid.height, grid.width), fill_value, dtype=dtype)
        for out_idx, band_idx in enumerate(band_indexes[:expected_channels]):
            reproject(
                source=rasterio.band(src, band_idx),
                destination=dst[out_idx],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=fill_value,
                resampling=resampling,
            )
    return dst


def valid_fraction(data: np.ndarray, nodata_zero: bool) -> float:
    finite = np.isfinite(data)
    if nodata_zero:
        finite &= data != 0
    if data.ndim == 3:
        valid = finite.any(axis=0)
    else:
        valid = finite
    return float(valid.mean()) if valid.size else 0.0


def reference_profile(path: str | Path) -> dict:
    with rasterio.open(path) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype="float32", nodata=np.nan)
    return profile
