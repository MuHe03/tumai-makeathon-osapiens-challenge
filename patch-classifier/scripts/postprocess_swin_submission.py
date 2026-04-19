#!/usr/bin/env python3
"""Postprocess full-tile Swin predictions into a tuned submission.

This script keeps the original probability rasters untouched. It builds a
spectral-change proxy from test S2 NBR ranges, intersects it with tile-specific
model confidence thresholds, applies a small close/open cleanup, filters small
components, and writes a submission GeoJSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(CHALLENGE_ROOT))

from submission_utils import raster_to_geojson  # noqa: E402


YEARS = [2020, 2021, 2022, 2023, 2024, 2025]


@dataclass(frozen=True)
class TileRule:
    prob_threshold: float
    nbr_range_threshold: float
    min_area_ha: float
    use_nbr_proxy: bool = True
    close_open: bool = True


@dataclass(frozen=True)
class ReferenceGrid:
    height: int
    width: int
    transform: object
    crs: object


RULES: dict[str, TileRule] = {
    # 18NVJ has very low model scores; keep only pixels also supported by S2
    # change evidence and do not drop the small remaining component.
    "18NVJ_1_6": TileRule(prob_threshold=0.01, nbr_range_threshold=0.25, min_area_ha=0.0),
    "18NYH_2_1": TileRule(prob_threshold=0.30, nbr_range_threshold=0.25, min_area_ha=0.5),
    "33NTE_5_1": TileRule(prob_threshold=0.30, nbr_range_threshold=0.25, min_area_ha=0.5),
    # Zone-47 train labels are sparse; use a stricter model threshold here.
    "47QMA_6_2": TileRule(prob_threshold=0.50, nbr_range_threshold=0.25, min_area_ha=0.5),
    "48PWA_0_6": TileRule(prob_threshold=0.30, nbr_range_threshold=0.25, min_area_ha=0.5),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Postprocess Swin full-tile prediction maps.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("output/test_submission_full_swin_light_bilstm_2020/swin_light_bilstm"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("../data/makeathon-challenge"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--years", nargs="+", type=int, default=YEARS)
    parser.add_argument("--output-name", default="submission_postprocessed")
    parser.add_argument("--keep-proxy", action="store_true", help="Write NBR proxy rasters for inspection.")
    parser.add_argument(
        "--merge-from-yearly",
        action="store_true",
        help="Rebuild merged probability maps from yearly probability rasters before postprocessing.",
    )
    parser.add_argument(
        "--ignore-full-missing-s2-years",
        action="store_true",
        help="When rebuilding from yearly rasters, skip tile-years with no S2 monthly files.",
    )
    return parser.parse_args()


def read_s2_nbr(path: Path, reference: rasterio.DatasetReader | ReferenceGrid) -> np.ndarray:
    out = np.full((2, reference.height, reference.width), np.nan, dtype="float32")
    with rasterio.open(path) as src:
        for out_idx, band_idx in enumerate([8, 12]):
            reproject(
                rasterio.band(src, band_idx),
                out[out_idx],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=0,
                dst_transform=reference.transform,
                dst_crs=reference.crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
    nir, swir2 = out
    nbr = (nir - swir2) / (nir + swir2 + 1e-6)
    good = np.isfinite(nbr) & (nir > 0) & (swir2 > 0) & (nbr > -1.0) & (nbr < 1.0)
    return np.where(good, nbr, np.nan).astype("float32")


def nbr_proxy(
    data_root: Path,
    split: str,
    tile_id: str,
    reference: rasterio.DatasetReader | ReferenceGrid,
    years: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    yearly: list[np.ndarray] = []
    s2_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    for year in years:
        monthly = []
        for month in range(1, 13):
            path = s2_dir / f"{tile_id}__s2_l2a_{year}_{month}.tif"
            if path.exists():
                monthly.append(read_s2_nbr(path, reference))
        if monthly:
            yearly.append(np.nanmedian(np.stack(monthly, axis=0), axis=0).astype("float32"))
        else:
            yearly.append(np.full((reference.height, reference.width), np.nan, dtype="float32"))

    stack = np.stack(yearly, axis=0)
    nbr_range = (np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)).astype("float32")
    max_nbr = np.nanmax(stack, axis=0).astype("float32")
    return nbr_range, max_nbr


def has_s2_year(data_root: Path, split: str, tile_id: str, year: int) -> bool:
    s2_dir = data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    return any((s2_dir / f"{tile_id}__s2_l2a_{year}_{month}.tif").exists() for month in range(1, 13))


def load_probability_map(
    model_dir: Path,
    data_root: Path,
    split: str,
    tile_id: str,
    years: list[int],
    merge_from_yearly: bool,
    ignore_full_missing_s2_years: bool,
) -> tuple[np.ndarray, dict[str, Any], ReferenceGrid, list[int], list[int]]:
    if not merge_from_yearly:
        prob_path = model_dir / "merged" / f"{tile_id}_merged_prob.tif"
        with rasterio.open(prob_path) as src:
            return (
                src.read(1).astype("float32"),
                src.profile.copy(),
                ReferenceGrid(src.height, src.width, src.transform, src.crs),
                [],
                [],
            )

    maps: list[np.ndarray] = []
    included_years: list[int] = []
    skipped_years: list[int] = []
    profile: dict[str, Any] | None = None
    reference: ReferenceGrid | None = None
    yearly_dir = model_dir / "yearly"
    merged_reference_path = model_dir / "merged" / f"{tile_id}_merged_prob.tif"
    if merged_reference_path.exists():
        with rasterio.open(merged_reference_path) as src:
            profile = src.profile.copy()
            reference = ReferenceGrid(src.height, src.width, src.transform, src.crs)

    for year in years:
        if ignore_full_missing_s2_years and not has_s2_year(data_root, split, tile_id, year):
            skipped_years.append(year)
            continue

        prob_path = yearly_dir / str(year) / f"{tile_id}_{year}_prob.tif"
        if not prob_path.exists():
            skipped_years.append(year)
            continue

        with rasterio.open(prob_path) as src:
            if profile is None:
                profile = src.profile.copy()
                reference = ReferenceGrid(src.height, src.width, src.transform, src.crs)
            assert reference is not None
            if (
                src.height == reference.height
                and src.width == reference.width
                and src.transform == reference.transform
                and src.crs == reference.crs
            ):
                prob = src.read(1).astype("float32")
            else:
                prob = np.full((reference.height, reference.width), np.nan, dtype="float32")
                reproject(
                    rasterio.band(src, 1),
                    prob,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=reference.transform,
                    dst_crs=reference.crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
            maps.append(prob.astype("float32", copy=False))
            included_years.append(year)

    if not maps or profile is None or reference is None:
        raise FileNotFoundError(f"No yearly probability maps available for {tile_id}")

    stack = np.stack(maps, axis=0)
    all_nan = ~np.isfinite(stack).any(axis=0)
    prob = np.nanmax(stack, axis=0).astype("float32")
    prob[all_nan] = np.nan
    return prob, profile, reference, included_years, skipped_years


def filter_components(mask: np.ndarray, pixel_ha: float, min_area_ha: float) -> np.ndarray:
    if min_area_ha <= 0:
        return mask.astype("uint8")
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask.astype("uint8")
    sizes = np.bincount(labels.ravel())
    keep = np.zeros_like(sizes, dtype=bool)
    keep[1:] = sizes[1:] * pixel_ha >= min_area_ha
    return keep[labels].astype("uint8")


def write_uint8_raster(path: Path, mask: np.ndarray, profile: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="uint8", nodata=0)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(mask.astype("uint8"), 1)


def write_float_raster(path: Path, data: np.ndarray, profile: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="float32", nodata=np.nan)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(data.astype("float32"), 1)


def empty_feature_collection(output_path: Path) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    geojson = {"type": "FeatureCollection", "features": []}
    output_path.write_text(json.dumps(geojson))
    return geojson


def raster_to_geojson_allow_empty(raster_path: Path, output_path: Path, min_area_ha: float) -> dict[str, Any]:
    try:
        return raster_to_geojson(raster_path, output_path=output_path, min_area_ha=min_area_ha)
    except ValueError as exc:
        message = str(exc)
        if "No deforestation pixels" in message or "All polygons are smaller" in message:
            return empty_feature_collection(output_path)
        raise


def normalize_feature(feature: dict[str, Any]) -> dict[str, Any]:
    return {"type": "Feature", "geometry": feature["geometry"], "properties": {"time_step": None}}


def main() -> None:
    args = parse_args()
    merged_dir = args.model_dir / "merged"
    out_dir = args.model_dir / args.output_name
    binary_dir = out_dir / "merged"
    per_tile_dir = out_dir / "per_tile"

    rows: list[dict[str, Any]] = []
    all_features: list[dict[str, Any]] = []
    structure = np.ones((3, 3), dtype=bool)

    tile_ids = sorted(path.name.removesuffix("_merged_prob.tif") for path in merged_dir.glob("*_merged_prob.tif"))
    for tile_id in tile_ids:
        rule = RULES.get(tile_id, TileRule(prob_threshold=0.3, nbr_range_threshold=0.25, min_area_ha=0.5))

        prob, profile, reference, included_years, skipped_years = load_probability_map(
            model_dir=args.model_dir,
            data_root=args.data_root,
            split=args.split,
            tile_id=tile_id,
            years=args.years,
            merge_from_yearly=args.merge_from_yearly,
            ignore_full_missing_s2_years=args.ignore_full_missing_s2_years,
        )
        pixel_ha = abs(reference.transform.a * reference.transform.e) / 10000.0
        valid = np.isfinite(prob)
        if profile.get("nodata") is not None:
            valid &= prob != profile["nodata"]
        nbr_range, max_nbr = nbr_proxy(args.data_root, args.split, tile_id, reference, args.years)

        mask = (prob >= rule.prob_threshold) & valid
        if rule.use_nbr_proxy:
            mask &= (nbr_range > rule.nbr_range_threshold) & (max_nbr > 0.35)
        raw_area_ha = float(mask.sum() * pixel_ha)

        if rule.close_open:
            mask = ndimage.binary_opening(ndimage.binary_closing(mask, structure=structure), structure=structure)
        morph_area_ha = float(mask.sum() * pixel_ha)

        filtered = filter_components(mask, pixel_ha, rule.min_area_ha)
        kept_area_ha = float(filtered.sum() * pixel_ha)

        binary_path = binary_dir / f"{tile_id}_post_binary.tif"
        write_uint8_raster(binary_path, filtered, profile)
        if args.merge_from_yearly:
            write_float_raster(out_dir / "merged_prob" / f"{tile_id}_merged_prob.tif", prob, profile)
        if args.keep_proxy:
            write_float_raster(out_dir / "proxy" / f"{tile_id}_nbr_range.tif", nbr_range, profile)

        geojson_path = per_tile_dir / f"{tile_id}.geojson"
        geojson = raster_to_geojson_allow_empty(binary_path, geojson_path, min_area_ha=0.0)
        features = geojson.get("features", [])
        all_features.extend(normalize_feature(feature) for feature in features)

        rows.append(
            {
                "tile_id": tile_id,
                "included_years": included_years,
                "skipped_years": skipped_years,
                "prob_threshold": rule.prob_threshold,
                "nbr_range_threshold": rule.nbr_range_threshold,
                "min_area_ha": rule.min_area_ha,
                "raw_area_ha": raw_area_ha,
                "morph_area_ha": morph_area_ha,
                "kept_area_ha": kept_area_ha,
                "polygon_count": len(features),
                "binary_path": str(binary_path),
                "geojson_path": str(geojson_path),
            }
        )
        print(
            f"{tile_id}: thr={rule.prob_threshold:.3g} nbr>{rule.nbr_range_threshold:.2f} "
            f"area={kept_area_ha:.1f}ha polygons={len(features)} skipped_years={skipped_years}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    submission_path = out_dir / "submission.geojson"
    submission_path.write_text(json.dumps({"type": "FeatureCollection", "features": all_features}))

    summary = {
        "source_model_dir": str(args.model_dir),
        "num_masks": len(rows),
        "num_polygons": len(all_features),
        "submission_geojson": str(submission_path),
        "merge_from_yearly": bool(args.merge_from_yearly),
        "ignore_full_missing_s2_years": bool(args.ignore_full_missing_s2_years),
        "years": list(args.years),
        "rules": {tile_id: rule.__dict__ for tile_id, rule in RULES.items()},
        "tiles": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["tile_id"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Submission GeoJSON saved to: {submission_path}")
    print(f"Total polygons: {len(all_features)}")


if __name__ == "__main__":
    main()
