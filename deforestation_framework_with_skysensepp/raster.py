"""Raster IO helpers with explicit reprojection onto a target grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.warp import reproject


@dataclass(frozen=True)
class ReferenceGrid:
    """Spatial grid used by tensors in one training sample."""

    crs: object
    transform: Affine
    height: int
    width: int


def first_existing(paths: Iterable[Path]) -> Path | None:
    """Return the first existing raster path from a candidate list."""

    for path in paths:
        if path.exists():
            return path
    return None


def raster_shape(path: Path) -> tuple[int, int]:
    """Return raster height and width."""

    with rasterio.open(path) as src:
        return src.height, src.width


def window_for_patch(
    height: int,
    width: int,
    patch_size: int,
    rng: np.random.Generator,
) -> Window:
    """Sample a bounded square window from a raster."""

    if patch_size >= height or patch_size >= width:
        return Window(0, 0, width, height)

    row = int(rng.integers(0, height - patch_size + 1))
    col = int(rng.integers(0, width - patch_size + 1))
    return Window(col, row, patch_size, patch_size)


def grid_from_raster(path: Path, window: Window | None = None) -> ReferenceGrid:
    """Build a target grid from a raster and optional window."""

    with rasterio.open(path) as src:
        if window is None:
            return ReferenceGrid(src.crs, src.transform, src.height, src.width)
        transform = src.window_transform(window)
        return ReferenceGrid(
            crs=src.crs,
            transform=transform,
            height=int(window.height),
            width=int(window.width),
        )


def _normalise_indexes(indexes: int | Sequence[int] | None, count: int) -> list[int]:
    if indexes is None:
        return list(range(1, count + 1))
    if isinstance(indexes, int):
        return [indexes]
    return list(indexes)


def read_window(
    path: Path | None,
    window: Window,
    indexes: int | Sequence[int] | None = None,
    fill_value: float = 0.0,
    dtype: str | np.dtype = "float32",
    out_shape: tuple[int, int] | None = None,
    expected_channels: int | None = None,
) -> np.ndarray:
    """Read a raster window into ``C x H x W``.

    Missing rasters are represented by zeros so a tile can still be used when a
    month or orbit is absent.
    """

    height = int(out_shape[0] if out_shape is not None else window.height)
    width = int(out_shape[1] if out_shape is not None else window.width)
    if path is None or not path.exists():
        channels = expected_channels or 1
        return np.full((channels, height, width), fill_value, dtype=dtype)

    with rasterio.open(path) as src:
        band_indexes = _normalise_indexes(indexes, src.count)
        read_shape = (len(band_indexes), height, width)
        data = src.read(
            band_indexes,
            window=window,
            boundless=True,
            fill_value=fill_value,
            out_shape=read_shape,
        )
    return np.nan_to_num(data.astype(dtype, copy=False), nan=fill_value)


def read_reprojected(
    path: Path | None,
    grid: ReferenceGrid,
    indexes: int | Sequence[int] | None = None,
    resampling: Resampling = Resampling.bilinear,
    fill_value: float = 0.0,
    dtype: str | np.dtype = "float32",
    expected_channels: int | None = None,
) -> np.ndarray:
    """Read and reproject a raster onto ``grid`` as ``C x H x W``."""

    if path is None or not path.exists():
        channels = expected_channels or 1
        return np.full((channels, grid.height, grid.width), fill_value, dtype=dtype)

    with rasterio.open(path) as src:
        band_indexes = _normalise_indexes(indexes, src.count)
        out = np.full(
            (len(band_indexes), grid.height, grid.width),
            fill_value,
            dtype=dtype,
        )
        for out_idx, src_idx in enumerate(band_indexes):
            reproject(
                source=rasterio.band(src, src_idx),
                destination=out[out_idx],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=grid.transform,
                dst_crs=grid.crs,
                dst_nodata=fill_value,
                resampling=resampling,
            )
    return np.nan_to_num(out, nan=fill_value)


def to_float_tensor_array(data: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Cast raster data to finite ``float32`` and optionally divide by a scale."""

    out = np.nan_to_num(data.astype("float32", copy=False), nan=0.0)
    if scale is not None:
        out = out / scale
    return out
