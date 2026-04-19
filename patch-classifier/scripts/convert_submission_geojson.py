#!/usr/bin/env python3
"""Convert prediction rasters to challenge submission GeoJSON.

This follows the submission section in ../challenge.ipynb:
1. ensure the raster is binary uint8;
2. call submission_utils.raster_to_geojson;
3. write per-tile GeoJSON files and one merged submission.geojson.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(CHALLENGE_ROOT))

from submission_utils import raster_to_geojson  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert binary prediction GeoTIFFs to a submission GeoJSON.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output/test_submission_full/swin_light_bilstm/merged"),
        help="Directory containing prediction rasters.",
    )
    parser.add_argument(
        "--pattern",
        default="*_merged_binary.tif",
        help="Glob pattern under input-dir. Use '*_prob.tif' with --threshold for probability rasters.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/test_submission_full/swin_light_bilstm/submission"),
        help="Directory for per-tile GeoJSONs, merged submission.geojson, and summaries.",
    )
    parser.add_argument("--min-area-ha", type=float, default=0.5, help="Minimum polygon area passed to submission_utils.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="If set, binarize input rasters with pred >= threshold. If omitted, non-zero pixels are treated as 1.",
    )
    parser.add_argument(
        "--tile-suffix",
        default="_merged_binary.tif",
        help="Suffix stripped from raster filename to get tile_id.",
    )
    return parser.parse_args()


def empty_feature_collection(output_path: Path | None = None) -> dict[str, Any]:
    geojson = {"type": "FeatureCollection", "features": []}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(geojson))
    return geojson


def binary_temp_raster(raster_path: Path, threshold: float | None) -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    tmpdir = tempfile.TemporaryDirectory()
    tmp_path = Path(tmpdir.name) / f"{raster_path.stem}_binary.tif"

    with rasterio.open(raster_path) as src:
        pred = src.read(1)
        meta = src.meta.copy()

    if threshold is None:
        binary = (np.nan_to_num(pred, nan=0.0) > 0).astype("uint8")
    else:
        binary = (np.nan_to_num(pred, nan=0.0) >= threshold).astype("uint8")
    meta.update(dtype="uint8", count=1, nodata=0)

    with rasterio.open(tmp_path, "w", **meta) as dst:
        dst.write(binary, 1)
    return tmp_path, tmpdir


def convert_one(raster_path: Path, output_path: Path, min_area_ha: float, threshold: float | None) -> dict[str, Any]:
    binary_path, tmpdir = binary_temp_raster(raster_path, threshold)
    try:
        try:
            return raster_to_geojson(binary_path, output_path=output_path, min_area_ha=min_area_ha)
        except ValueError as exc:
            message = str(exc)
            if "No deforestation pixels" in message or "All polygons are smaller" in message:
                return empty_feature_collection(output_path)
            raise
    finally:
        tmpdir.cleanup()


def normalize_feature(feature: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": feature["geometry"],
        "properties": {"time_step": None},
    }


def tile_id_from_path(path: Path, tile_suffix: str) -> str:
    if path.name.endswith(tile_suffix):
        return path.name[: -len(tile_suffix)]
    return path.stem


def main() -> None:
    args = parse_args()
    rasters = sorted(args.input_dir.glob(args.pattern))
    if not rasters:
        raise FileNotFoundError(f"No rasters found: {args.input_dir / args.pattern}")

    per_tile_dir = args.output_dir / "per_tile"
    per_tile_dir.mkdir(parents=True, exist_ok=True)
    all_features: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for raster_path in rasters:
        tile_id = tile_id_from_path(raster_path, args.tile_suffix)
        geojson_path = per_tile_dir / f"{tile_id}.geojson"
        geojson = convert_one(
            raster_path=raster_path,
            output_path=geojson_path,
            min_area_ha=args.min_area_ha,
            threshold=args.threshold,
        )
        features = geojson.get("features", [])
        all_features.extend(normalize_feature(feature) for feature in features)
        rows.append(
            {
                "tile_id": tile_id,
                "raster_path": str(raster_path),
                "geojson_path": str(geojson_path),
                "polygon_count": len(features),
            }
        )
        print(f"{tile_id}: {len(features)} polygons")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = args.output_dir / "submission.geojson"
    submission_path.write_text(json.dumps({"type": "FeatureCollection", "features": all_features}))

    summary = {
        "input_dir": str(args.input_dir),
        "pattern": args.pattern,
        "threshold": args.threshold,
        "min_area_ha": args.min_area_ha,
        "num_masks": len(rasters),
        "num_polygons": len(all_features),
        "submission_geojson": str(submission_path),
        "tiles": rows,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (args.output_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tile_id", "raster_path", "geojson_path", "polygon_count"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Submission GeoJSON saved to: {submission_path}")
    print(f"Total polygons: {len(all_features)}")


if __name__ == "__main__":
    main()
