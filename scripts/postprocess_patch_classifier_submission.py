#!/usr/bin/env python3
"""Post-process merged patch-classifier probabilities into a new submission."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from scipy import ndimage as ndi
from shapely.geometry import shape
from tqdm import tqdm

from submission_utils import raster_to_geojson


DEFAULT_BASE_DIR = Path("patch-classifier/output/test_submission_full/swin_light_bilstm")
DEFAULT_DATA_ROOT = Path("data/makeathon-challenge")
DEFAULT_OUTPUT_NAME = "submission_post_hyst050_grow030_area05_hole01_refndvi"

RED_BAND = 4
NIR_BAND = 8


@dataclass(frozen=True)
class ComponentKeepDecision:
    keep: bool
    mean_ref_ndvi: float
    forest_frac: float
    max_prob: float
    area_ha: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply GIS/remote-sensing-aware post-processing to merged patch-classifier "
            "probability maps and create a new submission subdirectory."
        )
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--prob-dir", type=Path, default=None)
    parser.add_argument("--output-name", default=DEFAULT_OUTPUT_NAME)
    parser.add_argument("--low-threshold", type=float, default=0.30)
    parser.add_argument("--high-threshold", type=float, default=0.50)
    parser.add_argument("--min-area-ha", type=float, default=0.50)
    parser.add_argument("--max-hole-area-ha", type=float, default=0.10)
    parser.add_argument("--forest-ndvi-threshold", type=float, default=0.45)
    parser.add_argument("--component-mean-ndvi-min", type=float, default=0.35)
    parser.add_argument("--component-forest-frac-min", type=float, default=0.25)
    parser.add_argument("--omit-time-step", action="store_true")
    return parser.parse_args()


def available_years(data_root: Path, split: str, tile_id: str) -> list[int]:
    tile_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    years = sorted({int(path.stem.split("_")[-2]) for path in tile_dir.glob("*.tif")})
    return years


def reference_year(data_root: Path, split: str, tile_id: str) -> int:
    years = available_years(data_root, split, tile_id)
    if not years:
        raise FileNotFoundError(f"No Sentinel-2 rasters found for {tile_id} in split {split}.")
    return 2020 if 2020 in years else min(years)


def s2_paths(data_root: Path, split: str, tile_id: str, year: int) -> list[Path]:
    tile_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    return sorted(tile_dir.glob(f"{tile_id}__s2_l2a_{year}_*.tif"))


def reference_ndvi(data_root: Path, split: str, tile_id: str) -> tuple[int, np.ndarray]:
    ref_year = reference_year(data_root, split, tile_id)
    ndvi_stack = []
    for path in s2_paths(data_root, split, tile_id, ref_year):
        with rasterio.open(path) as src:
            red = src.read(RED_BAND).astype(np.float32)
            nir = src.read(NIR_BAND).astype(np.float32)
        valid = (red > 0) & (nir > 0)
        ndvi = np.full(red.shape, np.nan, dtype=np.float32)
        ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-6)
        ndvi_stack.append(ndvi)
    with np.errstate(all="ignore"):
        ndvi_year = np.nanmedian(np.stack(ndvi_stack, axis=0), axis=0).astype(np.float32)
    return ref_year, np.nan_to_num(ndvi_year, nan=0.0)


def component_sizes(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    labels, num = ndi.label(mask)
    if num == 0:
        return np.array([], dtype=np.int64), labels, 0
    sizes = np.bincount(labels.ravel())[1:]
    return sizes, labels, int(num)


def hysteresis_threshold(prob: np.ndarray, low: float, high: float) -> np.ndarray:
    low_mask = prob >= low
    high_mask = prob >= high
    if not np.any(low_mask):
        return low_mask
    labels, num = ndi.label(low_mask)
    if num == 0:
        return low_mask
    keep = np.zeros(num + 1, dtype=bool)
    high_labels = np.unique(labels[high_mask])
    keep[high_labels] = True
    keep[0] = False
    return keep[labels]


def fill_small_holes(mask: np.ndarray, max_hole_pixels: int) -> np.ndarray:
    if max_hole_pixels <= 0:
        return mask
    filled = ndi.binary_fill_holes(mask)
    holes = filled & ~mask
    sizes, labels, num = component_sizes(holes)
    if num == 0:
        return mask
    result = mask.copy()
    for idx, size in enumerate(sizes, start=1):
        if int(size) <= max_hole_pixels:
            result[labels == idx] = True
    return result


def filter_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    if min_pixels <= 1:
        return mask
    sizes, labels, num = component_sizes(mask)
    if num == 0:
        return mask
    keep = np.zeros(num + 1, dtype=bool)
    for idx, size in enumerate(sizes, start=1):
        if int(size) >= min_pixels:
            keep[idx] = True
    return keep[labels]


def component_forest_filter(
    mask: np.ndarray,
    prob: np.ndarray,
    ref_ndvi: np.ndarray,
    pixel_area_ha: float,
    forest_ndvi_threshold: float,
    component_mean_ndvi_min: float,
    component_forest_frac_min: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    sizes, labels, num = component_sizes(mask)
    if num == 0:
        return mask, []

    keep = np.zeros(num + 1, dtype=bool)
    details: list[dict[str, Any]] = []
    forest_mask = ref_ndvi >= forest_ndvi_threshold

    for idx, size in enumerate(sizes, start=1):
        comp = labels == idx
        area_ha = float(size * pixel_area_ha)
        mean_ref_ndvi = float(ref_ndvi[comp].mean()) if np.any(comp) else 0.0
        forest_frac = float(forest_mask[comp].mean()) if np.any(comp) else 0.0
        max_prob = float(prob[comp].max()) if np.any(comp) else 0.0
        decision = (
            mean_ref_ndvi >= component_mean_ndvi_min
            or forest_frac >= component_forest_frac_min
        )
        keep[idx] = decision
        details.append(
            {
                "component_id": idx,
                "area_ha": area_ha,
                "mean_ref_ndvi": mean_ref_ndvi,
                "forest_frac": forest_frac,
                "max_prob": max_prob,
                "keep": bool(decision),
            }
        )

    return keep[labels], details


def write_raster(array: np.ndarray, profile: dict[str, Any], output_path: Path, dtype: str, nodata: float | int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype=dtype, nodata=nodata, compress="deflate")
    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(array.astype(dtype, copy=False), 1)


def empty_feature_collection(output_path: Path | None = None) -> dict[str, Any]:
    geojson = {"type": "FeatureCollection", "features": []}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(geojson))
    return geojson


def raster_to_geojson_allow_empty(raster_path: Path, output_path: Path, min_area_ha: float) -> dict[str, Any]:
    try:
        return raster_to_geojson(raster_path=raster_path, output_path=output_path, min_area_ha=min_area_ha)
    except ValueError as exc:
        if "No deforestation pixels" in str(exc) or "All polygons are smaller" in str(exc):
            return empty_feature_collection(output_path)
        raise


def normalize_feature_for_submission(feature: dict[str, Any], omit_time_step: bool) -> dict[str, Any]:
    out = {"type": "Feature", "geometry": feature["geometry"]}
    if not omit_time_step:
        out["properties"] = {"time_step": None}
    return out


def write_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    prob_dir = args.prob_dir or (args.base_dir / "merged")
    output_root = args.base_dir / args.output_name
    binary_dir = output_root / "processed_binary"
    per_tile_dir = output_root / "per_tile"
    diagnostics_dir = output_root / "diagnostics"
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    merged_features: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    full_diagnostics: dict[str, Any] = {
        "config": {
            "low_threshold": args.low_threshold,
            "high_threshold": args.high_threshold,
            "min_area_ha": args.min_area_ha,
            "max_hole_area_ha": args.max_hole_area_ha,
            "forest_ndvi_threshold": args.forest_ndvi_threshold,
            "component_mean_ndvi_min": args.component_mean_ndvi_min,
            "component_forest_frac_min": args.component_forest_frac_min,
        },
        "tiles": {},
    }

    for prob_path in tqdm(sorted(prob_dir.glob("*_merged_prob.tif")), desc="postprocess"):
        tile_id = "_".join(prob_path.stem.split("_")[:3])
        with rasterio.open(prob_path) as src:
            prob = src.read(1).astype(np.float32)
            profile = src.profile.copy()
            pixel_area_ha = abs(float(src.transform.a * src.transform.e)) / 10000.0

        raw_low = prob >= args.low_threshold
        raw_high = prob >= args.high_threshold
        hyst = hysteresis_threshold(prob, args.low_threshold, args.high_threshold)
        hole_px_max = int(round(args.max_hole_area_ha / pixel_area_ha))
        filled = fill_small_holes(hyst, hole_px_max)
        min_component_pixels = int(round(args.min_area_ha / pixel_area_ha))
        area_filtered = filter_small_components(filled, min_component_pixels)

        ref_year, ref_ndvi = reference_ndvi(args.data_root, "test", tile_id)
        forest_filtered, component_details = component_forest_filter(
            area_filtered,
            prob,
            ref_ndvi,
            pixel_area_ha,
            args.forest_ndvi_threshold,
            args.component_mean_ndvi_min,
            args.component_forest_frac_min,
        )

        output_mask = forest_filtered.astype(np.uint8)
        binary_path = binary_dir / f"{tile_id}_merged_post_binary.tif"
        write_raster(output_mask, profile, binary_path, "uint8", 0)

        tile_geojson_path = per_tile_dir / f"{tile_id}.geojson"
        tile_geojson = raster_to_geojson_allow_empty(
            raster_path=binary_path,
            output_path=tile_geojson_path,
            min_area_ha=0.0,
        )

        for feature in tile_geojson.get("features", []):
            merged_features.append(normalize_feature_for_submission(feature, args.omit_time_step))

        tile_diag = {
            "reference_year": ref_year,
            "pixel_area_ha": pixel_area_ha,
            "raw_low_pixels": int(raw_low.sum()),
            "raw_high_pixels": int(raw_high.sum()),
            "after_hysteresis_pixels": int(hyst.sum()),
            "after_hole_fill_pixels": int(filled.sum()),
            "after_area_filter_pixels": int(area_filtered.sum()),
            "after_forest_filter_pixels": int(output_mask.sum()),
            "component_details": component_details,
        }
        full_diagnostics["tiles"][tile_id] = tile_diag
        (diagnostics_dir / f"{tile_id}.json").write_text(json.dumps(tile_diag, indent=2))

        summary_rows.append(
            {
                "tile_id": tile_id,
                "reference_year": ref_year,
                "raw_low_pixels": int(raw_low.sum()),
                "raw_high_pixels": int(raw_high.sum()),
                "after_hysteresis_pixels": int(hyst.sum()),
                "after_hole_fill_pixels": int(filled.sum()),
                "after_area_filter_pixels": int(area_filtered.sum()),
                "after_forest_filter_pixels": int(output_mask.sum()),
                "polygon_count": len(tile_geojson.get("features", [])),
                "binary_path": str(binary_path),
                "geojson_path": str(tile_geojson_path),
            }
        )

    submission = {"type": "FeatureCollection", "features": merged_features}
    submission_path = output_root / "submission.geojson"
    submission_path.write_text(json.dumps(submission))
    summary_json_path = output_root / "summary.json"
    summary_csv_path = output_root / "summary.csv"
    summary_json_path.write_text(
        json.dumps(
            {
                "base_dir": str(args.base_dir),
                "prob_dir": str(prob_dir),
                "output_root": str(output_root),
                "num_tiles": len(summary_rows),
                "num_polygons": len(merged_features),
                "submission_path": str(submission_path),
                "omit_time_step": bool(args.omit_time_step),
                "config": full_diagnostics["config"],
                "tiles": summary_rows,
            },
            indent=2,
        )
    )
    write_summary_csv(summary_rows, summary_csv_path)
    (output_root / "full_diagnostics.json").write_text(json.dumps(full_diagnostics, indent=2))

    print(
        json.dumps(
            {
                "output_root": str(output_root),
                "submission_path": str(submission_path),
                "summary_json": str(summary_json_path),
                "num_tiles": len(summary_rows),
                "num_polygons": len(merged_features),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
