"""Helpers for visualizing submission polygons on top of Sentinel-2 imagery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.plot import show

from .dataset import load_tile_ids
from .raster import grid_from_raster
from .weak_labels import WeakLabelBuilder


RED_BAND = 4
GREEN_BAND = 3
BLUE_BAND = 2


@dataclass(frozen=True)
class TileVisualizationData:
    tile_id: str
    split: str
    available_years: tuple[int, ...]
    reference_year: int
    target_year: int
    reference_rgb: np.ndarray
    target_rgb: np.ndarray
    raster_profile: dict
    polygons_wgs84: gpd.GeoDataFrame
    polygons_raster_crs: gpd.GeoDataFrame
    score: np.ndarray | None
    binary: np.ndarray | None
    weak_union: np.ndarray | None


def default_run_root() -> Path:
    return Path(
        "outputs/skysense_zero_shot_batch/test/"
        "skysensepp_release_s2_thr058_m1-2-3-4-5-6-7-8-9-10-11-12"
    )


def list_tiles(data_root: Path, split: str) -> list[str]:
    return load_tile_ids(data_root, split)


def tile_year_months(data_root: Path, split: str, tile_id: str) -> dict[int, list[int]]:
    tile_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    by_year: dict[int, list[int]] = {}
    for path in sorted(tile_dir.glob("*.tif")):
        parts = path.stem.split("_")
        if len(parts) < 2:
            continue
        try:
            year = int(parts[-2])
            month = int(parts[-1])
        except ValueError:
            continue
        by_year.setdefault(year, []).append(month)
    return {year: sorted(months) for year, months in sorted(by_year.items())}


def available_years(data_root: Path, split: str, tile_id: str) -> list[int]:
    return sorted(tile_year_months(data_root, split, tile_id))


def resolve_years(
    data_root: Path,
    split: str,
    tile_id: str,
    reference_year: int | None = None,
    target_year: int | None = None,
) -> tuple[list[int], int, int]:
    years = available_years(data_root, split, tile_id)
    if not years:
        raise FileNotFoundError(f"No Sentinel-2 rasters found for {tile_id} in split {split}.")

    if reference_year is None:
        reference_year = 2020 if 2020 in years else min(years)
    if reference_year not in years:
        earlier_or_equal = [year for year in years if year <= reference_year]
        reference_year = max(earlier_or_equal) if earlier_or_equal else min(years)

    if target_year is None:
        target_year = max(years)
    if target_year not in years:
        later_or_equal = [year for year in years if year >= target_year]
        target_year = min(later_or_equal) if later_or_equal else max(years)

    return years, int(reference_year), int(target_year)


def _rescale_rgb(rgb: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for idx in range(rgb.shape[0]):
        band = rgb[idx]
        valid = np.isfinite(band) & (band > 0)
        if valid.any():
            lo, hi = np.percentile(band[valid], [p_lo, p_hi])
        else:
            lo, hi = 0.0, 1.0
        out[idx] = np.clip((band - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return out


def yearly_rgb_composite(
    data_root: Path,
    split: str,
    tile_id: str,
    year: int,
) -> tuple[np.ndarray, dict]:
    tile_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    month_paths = sorted(tile_dir.glob(f"{tile_id}__s2_l2a_{year}_*.tif"))
    if not month_paths:
        raise FileNotFoundError(f"No Sentinel-2 observations found for {tile_id} {year}.")

    rgb_stack = []
    profile = None
    for path in month_paths:
        with rasterio.open(path) as src:
            rgb_stack.append(src.read((RED_BAND, GREEN_BAND, BLUE_BAND)).astype(np.float32))
            if profile is None:
                profile = src.profile.copy()

    rgb = np.nanmedian(np.stack(rgb_stack, axis=0), axis=0).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0)
    return _rescale_rgb(rgb), profile


def prediction_paths(run_root: Path, split: str, tile_id: str) -> tuple[Path, Path]:
    binary_path = run_root / "binary" / f"{tile_id}_{split}_binary.tif"
    score_path = run_root / "score" / f"{tile_id}_{split}_score.tif"
    return binary_path, score_path


def load_prediction_rasters(
    run_root: Path,
    split: str,
    tile_id: str,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    binary_path, score_path = prediction_paths(run_root, split, tile_id)
    binary = None
    score = None

    if binary_path.exists():
        with rasterio.open(binary_path) as src:
            binary = src.read(1)
    if score_path.exists():
        with rasterio.open(score_path) as src:
            score = src.read(1)
    return score, binary


def _empty_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs="EPSG:4326")


def load_tile_polygons(
    data_root: Path,
    split: str,
    tile_id: str,
    submission_path: Path,
    per_tile_dir: Path | None = None,
) -> gpd.GeoDataFrame:
    if per_tile_dir is not None:
        per_tile_path = per_tile_dir / f"{tile_id}.geojson"
        if per_tile_path.exists():
            return gpd.read_file(per_tile_path)

    if not submission_path.exists():
        return _empty_gdf()

    merged = gpd.read_file(submission_path)
    if merged.empty:
        return merged

    tile_index_path = data_root / "metadata" / f"{split}_tiles.geojson"
    tile_index = gpd.read_file(tile_index_path)
    tile_row = tile_index[tile_index["name"] == tile_id]
    if tile_row.empty:
        return _empty_gdf()

    if tile_row.crs != merged.crs:
        tile_row = tile_row.to_crs(merged.crs)
    tile_geom = tile_row.geometry.iloc[0]
    selected = merged.loc[merged.intersects(tile_geom)].copy()
    selected.reset_index(drop=True, inplace=True)
    return selected


def load_train_weak_union(
    data_root: Path,
    tile_id: str,
    years: Iterable[int],
    reference_path: Path,
) -> np.ndarray:
    grid = grid_from_raster(reference_path)
    builder = WeakLabelBuilder(root=data_root)
    union = np.zeros((grid.height, grid.width), dtype=bool)
    for year in years:
        labels = builder.build(tile_id, int(year), grid)
        union |= (labels.teacher_stack > 0).any(axis=0)
    return union.astype(np.uint8)


def load_tile_visualization_data(
    *,
    data_root: Path,
    run_root: Path,
    split: str,
    tile_id: str,
    submission_path: Path | None = None,
    per_tile_dir: Path | None = None,
    reference_year: int | None = None,
    target_year: int | None = None,
    load_train_union: bool = False,
) -> TileVisualizationData:
    if submission_path is None:
        submission_path = run_root / "submission" / "submission.geojson"
    if per_tile_dir is None:
        per_tile_dir = run_root / "submission" / "per_tile"

    years, reference_year, target_year = resolve_years(
        data_root=data_root,
        split=split,
        tile_id=tile_id,
        reference_year=reference_year,
        target_year=target_year,
    )
    reference_rgb, reference_profile = yearly_rgb_composite(data_root, split, tile_id, reference_year)
    target_rgb, _ = yearly_rgb_composite(data_root, split, tile_id, target_year)
    polygons_wgs84 = load_tile_polygons(
        data_root=data_root,
        split=split,
        tile_id=tile_id,
        submission_path=submission_path,
        per_tile_dir=per_tile_dir,
    )
    polygons_raster_crs = polygons_wgs84.to_crs(reference_profile["crs"]) if not polygons_wgs84.empty else polygons_wgs84
    score, binary = load_prediction_rasters(run_root, split, tile_id)

    weak_union = None
    if load_train_union and split == "train":
        reference_path = (
            data_root
            / "sentinel-2"
            / split
            / f"{tile_id}__s2_l2a"
            / f"{tile_id}__s2_l2a_{reference_year}_1.tif"
        )
        if not reference_path.exists():
            month_paths = sorted(reference_path.parent.glob(f"{tile_id}__s2_l2a_{reference_year}_*.tif"))
            if not month_paths:
                raise FileNotFoundError(f"No reference raster found for weak-label visualisation on {tile_id}.")
            reference_path = month_paths[0]
        weak_union = load_train_weak_union(
            data_root=data_root,
            tile_id=tile_id,
            years=[year for year in years if year >= 2021],
            reference_path=reference_path,
        )

    return TileVisualizationData(
        tile_id=tile_id,
        split=split,
        available_years=tuple(years),
        reference_year=reference_year,
        target_year=target_year,
        reference_rgb=reference_rgb,
        target_rgb=target_rgb,
        raster_profile=reference_profile,
        polygons_wgs84=polygons_wgs84,
        polygons_raster_crs=polygons_raster_crs,
        score=score,
        binary=binary,
        weak_union=weak_union,
    )


def polygon_area_stats(polygons_wgs84: gpd.GeoDataFrame) -> dict[str, float | int]:
    if polygons_wgs84.empty:
        return {
            "polygon_count": 0,
            "total_area_ha": 0.0,
            "mean_area_ha": 0.0,
            "max_area_ha": 0.0,
        }

    polygons_utm = polygons_wgs84.to_crs(polygons_wgs84.estimate_utm_crs())
    area_ha = polygons_utm.area / 10_000.0
    return {
        "polygon_count": int(len(polygons_wgs84)),
        "total_area_ha": float(area_ha.sum()),
        "mean_area_ha": float(area_ha.mean()),
        "max_area_ha": float(area_ha.max()),
    }


def plot_tile_visualization(
    data: TileVisualizationData,
    figsize: tuple[float, float] = (18.0, 12.0),
):
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.ravel()

    transform = data.raster_profile["transform"]
    polygons = data.polygons_raster_crs

    show(data.reference_rgb, transform=transform, ax=axes[0])
    if not polygons.empty:
        polygons.boundary.plot(ax=axes[0], color="cyan", linewidth=1.4)
    axes[0].set_title(f"{data.tile_id}: reference RGB ({data.reference_year})")

    show(data.target_rgb, transform=transform, ax=axes[1])
    if not polygons.empty:
        polygons.boundary.plot(ax=axes[1], color="cyan", linewidth=1.4)
    axes[1].set_title(f"{data.tile_id}: target RGB ({data.target_year})")

    if data.score is not None:
        show(data.score, transform=transform, ax=axes[2], cmap="inferno")
        if not polygons.empty:
            polygons.boundary.plot(ax=axes[2], color="cyan", linewidth=1.2)
        axes[2].set_title("Zero-shot score")
    else:
        axes[2].text(0.5, 0.5, "Score raster not found", ha="center", va="center")
        axes[2].set_axis_off()

    show(data.target_rgb, transform=transform, ax=axes[3])
    if data.binary is not None:
        show(
            np.ma.masked_where(data.binary == 0, data.binary),
            transform=transform,
            ax=axes[3],
            cmap="autumn",
            alpha=0.35,
        )
    if data.weak_union is not None:
        show(
            np.ma.masked_where(data.weak_union == 0, data.weak_union),
            transform=transform,
            ax=axes[3],
            cmap="Greens",
            alpha=0.20,
        )
    if not polygons.empty:
        polygons.boundary.plot(ax=axes[3], color="cyan", linewidth=1.4)
    title = "Target RGB + prediction mask + polygon"
    if data.weak_union is not None:
        title += " + weak-label union"
    axes[3].set_title(title)

    for ax in axes:
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.tight_layout()
    return fig, axes


__all__ = [
    "TileVisualizationData",
    "available_years",
    "default_run_root",
    "list_tiles",
    "load_tile_visualization_data",
    "plot_tile_visualization",
    "polygon_area_stats",
    "prediction_paths",
    "resolve_years",
    "tile_year_months",
    "yearly_rgb_composite",
]
