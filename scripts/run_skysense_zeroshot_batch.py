#!/usr/bin/env python3
"""Batch SkySense++ zero-shot inference over makeathon tiles."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import torch
from tqdm import tqdm

from deforestation_framework.dataset import load_tile_ids
from deforestation_framework.skysense_zero_shot import (
    DEFAULT_BACKBONE_CHECKPOINT,
    DEFAULT_DATA_ROOT,
    DEFAULT_REFERENCE_YEAR,
    DEFAULT_SKYSENSE_FINETUNE_ROOT,
    DEFAULT_TARGET_YEARS,
    SkySenseS2ZeroShotSegmenter,
)


DEFAULT_OUTPUT_ROOT = Path("outputs/skysense_zero_shot_batch")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the SkySense++ Sentinel-2 zero-shot baseline over one split "
            "and save tile-level score and binary GeoTIFFs."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--tile-ids", nargs="+", default=None)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_BACKBONE_CHECKPOINT)
    parser.add_argument(
        "--skysense-finetune-root",
        type=Path,
        default=DEFAULT_SKYSENSE_FINETUNE_ROOT,
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--reference-year", type=int, default=DEFAULT_REFERENCE_YEAR)
    parser.add_argument(
        "--target-years",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGET_YEARS),
    )
    parser.add_argument(
        "--feature-months",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of months used for backbone features, e.g. 1 4 7 10.",
    )
    parser.add_argument("--score-threshold", type=float, default=0.58)
    parser.add_argument("--gaussian-sigma", type=float, default=1.0)
    parser.add_argument("--min-component-pixels", type=int, default=8)
    parser.add_argument("--save-preview", action="store_true")
    return parser.parse_args()


def pixel_area_hectares(profile: dict, positive_pixels: int) -> float:
    transform = profile["transform"]
    pixel_area_m2 = abs(float(transform.a * transform.e))
    return float(positive_pixels * pixel_area_m2 / 10_000.0)


def resolve_tile_ids(data_root: Path, split: str, requested: list[str] | None) -> list[str]:
    if requested:
        return [str(tile_id) for tile_id in requested]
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


def resolve_reference_year(
    *,
    available_year_months: dict[int, list[int]],
    requested_year: int,
    target_years: list[int],
    feature_months: list[int] | None,
) -> int:
    allowed_months = set(range(1, 13) if feature_months is None else feature_months)
    usable_years = sorted(
        year for year, months in available_year_months.items() if any(month in allowed_months for month in months)
    )
    if not usable_years:
        raise FileNotFoundError("No usable Sentinel-2 reference months found.")
    if requested_year in usable_years:
        return requested_year
    earlier_or_equal = [year for year in usable_years if year <= requested_year]
    if earlier_or_equal:
        return max(earlier_or_equal)
    pre_target = [year for year in usable_years if year < min(int(year) for year in target_years)]
    if pre_target:
        return max(pre_target)
    return min(usable_years)


def output_dir_for_run(args: argparse.Namespace) -> Path:
    threshold_key = f"thr{int(round(args.score_threshold * 100)):03d}"
    month_key = (
        "allmonths"
        if args.feature_months is None
        else "m" + "-".join(str(month) for month in args.feature_months)
    )
    checkpoint_key = args.checkpoint_path.stem
    return args.output_root / args.split / f"{checkpoint_key}_{threshold_key}_{month_key}"


def write_summary_csv(rows: list[dict], output_path: Path) -> None:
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
    tile_ids = resolve_tile_ids(args.data_root, args.split, args.tile_ids)
    run_dir = output_dir_for_run(args)
    binary_dir = run_dir / "binary"
    score_dir = run_dir / "score"
    preview_dir = run_dir / "preview"
    run_dir.mkdir(parents=True, exist_ok=True)

    segmenter = SkySenseS2ZeroShotSegmenter(
        data_root=args.data_root,
        checkpoint_path=args.checkpoint_path,
        skysense_finetune_root=args.skysense_finetune_root,
        device=args.device,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        feature_months=args.feature_months,
    )

    summary_rows: list[dict] = []
    summary: dict[str, dict] = {}
    failures: dict[str, str] = {}

    for tile_id in tqdm(tile_ids, desc=f"zeroshot-{args.split}"):
        available = tile_year_months(args.data_root, args.split, tile_id)
        target_years = [int(year) for year in args.target_years if int(year) in available]
        if not target_years:
            failures[tile_id] = "No target years from --target-years exist for this tile."
            tqdm.write(f"[skip] {tile_id}: {failures[tile_id]}")
            continue

        try:
            reference_year = resolve_reference_year(
                available_year_months=available,
                requested_year=int(args.reference_year),
                target_years=target_years,
                feature_months=None if args.feature_months is None else [int(month) for month in args.feature_months],
            )
            if reference_year != int(args.reference_year):
                tqdm.write(
                    f"[fallback] {tile_id}: requested reference year {args.reference_year} -> using {reference_year}"
                )

            result = segmenter.predict_tile(
                tile_id=tile_id,
                split=args.split,
                reference_year=reference_year,
                target_years=target_years,
                score_threshold=args.score_threshold,
                gaussian_sigma=args.gaussian_sigma,
                min_component_pixels=args.min_component_pixels,
            )
        except Exception as exc:
            failures[tile_id] = f"{type(exc).__name__}: {exc}"
            tqdm.write(f"[skip] {tile_id}: {failures[tile_id]}")
            continue

        binary_path = binary_dir / f"{tile_id}_{args.split}_binary.tif"
        score_path = score_dir / f"{tile_id}_{args.split}_score.tif"
        segmenter.write_raster(result, binary_path, kind="binary")
        segmenter.write_raster(result, score_path, kind="score")

        preview_path = None
        if args.save_preview:
            import matplotlib.pyplot as plt

            preview_dir.mkdir(parents=True, exist_ok=True)
            preview_path = preview_dir / f"{tile_id}_{args.split}_preview.png"
            fig, _ = segmenter.plot_prediction(result)
            fig.savefig(preview_path, dpi=180, bbox_inches="tight")
            plt.close(fig)

        positive_pixels = int(result.binary.sum())
        tile_summary = {
            "tile_id": tile_id,
            "split": args.split,
            "reference_year_used": int(result.reference_year),
            "target_years_used": ",".join(str(year) for year in result.target_years),
            "positive_pixels": positive_pixels,
            "positive_area_ha": round(
                pixel_area_hectares(result.reference_profile, positive_pixels),
                4,
            ),
            "score_mean": round(float(result.score.mean()), 6),
            "score_max": round(float(result.score.max()), 6),
            "binary_path": str(binary_path),
            "score_path": str(score_path),
            "preview_path": str(preview_path) if preview_path is not None else None,
        }
        summary_rows.append(tile_summary)
        summary[tile_id] = tile_summary

    summary_json = {
        "split": args.split,
        "tile_ids": tile_ids,
        "requested_reference_year": int(args.reference_year),
        "requested_target_years": [int(year) for year in args.target_years],
        "feature_months": None if args.feature_months is None else [int(month) for month in args.feature_months],
        "score_threshold": float(args.score_threshold),
        "gaussian_sigma": float(args.gaussian_sigma),
        "min_component_pixels": int(args.min_component_pixels),
        "device": str(segmenter.device),
        "checkpoint_path": str(args.checkpoint_path),
        "binary_dir": str(binary_dir),
        "score_dir": str(score_dir),
        "num_requested_tiles": len(tile_ids),
        "num_completed_tiles": len(summary),
        "num_failed_tiles": len(failures),
        "failures": failures,
        "tiles": summary,
    }

    summary_json_path = run_dir / "summary.json"
    summary_csv_path = run_dir / "summary.csv"
    summary_json_path.write_text(json.dumps(summary_json, indent=2))
    write_summary_csv(summary_rows, summary_csv_path)

    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "num_requested_tiles": len(tile_ids),
                "num_completed_tiles": len(summary),
                "num_failed_tiles": len(failures),
                "binary_dir": str(binary_dir),
                "score_dir": str(score_dir),
                "summary_json": str(summary_json_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
