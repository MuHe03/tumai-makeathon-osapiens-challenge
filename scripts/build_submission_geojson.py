#!/usr/bin/env python3
"""Convert predicted binary rasters into per-tile and merged submission GeoJSON."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from submission_utils import raster_to_geojson


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Batch-convert binary GeoTIFF masks into per-tile GeoJSONs and one "
            "merged submission GeoJSON."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*_binary.tif")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merged-name", default="submission.geojson")
    parser.add_argument("--min-area-ha", type=float, default=0.5)
    parser.add_argument(
        "--time-step",
        default=None,
        help="Optional YYMM string applied to every output feature, e.g. 2204.",
    )
    parser.add_argument(
        "--omit-time-step",
        action="store_true",
        help="If set, remove properties.time_step entirely from final output features.",
    )
    return parser.parse_args()


def empty_feature_collection(output_path: Path | None = None) -> dict[str, Any]:
    geojson = {"type": "FeatureCollection", "features": []}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(geojson))
    return geojson


def raster_to_geojson_allow_empty(
    raster_path: Path, output_path: Path, min_area_ha: float
) -> dict[str, Any]:
    try:
        return raster_to_geojson(
            raster_path=raster_path,
            output_path=output_path,
            min_area_ha=min_area_ha,
        )
    except ValueError as exc:
        message = str(exc)
        if "No deforestation pixels" in message or "All polygons are smaller" in message:
            return empty_feature_collection(output_path)
        raise


def infer_tile_id(mask_path: Path) -> str:
    stem = mask_path.stem
    for suffix in ("_binary", "_mask", "_union_mask"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for suffix in ("_train", "_test"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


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


def normalize_feature_for_submission(
    feature: dict[str, Any],
    time_step: str | None,
    omit_time_step: bool,
) -> dict[str, Any]:
    normalized = {
        "type": "Feature",
        "geometry": feature["geometry"],
    }
    if not omit_time_step:
        normalized["properties"] = {"time_step": time_step}
    return normalized


def main() -> None:
    args = parse_args()
    mask_paths = sorted(args.input_dir.glob(args.pattern))
    if not mask_paths:
        raise FileNotFoundError(
            f"No masks matched pattern {args.pattern!r} under {args.input_dir}."
        )

    per_tile_dir = args.output_dir / "per_tile"
    per_tile_dir.mkdir(parents=True, exist_ok=True)

    merged_features: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mask_path in tqdm(mask_paths, desc="geojson"):
        tile_id = infer_tile_id(mask_path)
        tile_geojson_path = per_tile_dir / f"{tile_id}.geojson"
        tile_geojson = raster_to_geojson_allow_empty(
            raster_path=mask_path,
            output_path=tile_geojson_path,
            min_area_ha=args.min_area_ha,
        )

        features = tile_geojson.get("features", [])
        for feature in features:
            merged_features.append(
                normalize_feature_for_submission(
                    copy.deepcopy(feature),
                    time_step=args.time_step,
                    omit_time_step=bool(args.omit_time_step),
                )
            )

        summary_rows.append(
            {
                "tile_id": tile_id,
                "mask_path": str(mask_path),
                "geojson_path": str(tile_geojson_path),
                "polygon_count": len(features),
            }
        )

    merged_geojson = {"type": "FeatureCollection", "features": merged_features}
    merged_path = args.output_dir / args.merged_name
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    merged_path.write_text(json.dumps(merged_geojson))

    summary_json = {
        "input_dir": str(args.input_dir),
        "pattern": args.pattern,
        "min_area_ha": float(args.min_area_ha),
        "num_masks": len(mask_paths),
        "num_polygons": len(merged_features),
        "merged_geojson_path": str(merged_path),
        "tiles": summary_rows,
    }
    summary_json_path = args.output_dir / "summary.json"
    summary_csv_path = args.output_dir / "summary.csv"
    summary_json_path.write_text(json.dumps(summary_json, indent=2))
    write_summary_csv(summary_rows, summary_csv_path)

    print(json.dumps(
        {
            "merged_geojson": str(merged_path),
            "summary_json": str(summary_json_path),
            "num_masks": len(mask_paths),
            "num_polygons": len(merged_features),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
