#!/usr/bin/env python3
"""Batch SkySense++ makeathon inference with tile-level year union outputs.

This script runs the fine-tuned mmseg temporal model over either the train or
test split, aggregates yearly predictions into one final union mask per tile,
exports GeoTIFF masks and GeoJSON polygons, and computes a weak-label union
IoU proxy on the train split.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner.checkpoint import load_checkpoint
from mmengine.utils import import_modules_from_strings
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_ROOT = REPO_ROOT / "SkySensePlusPlus" / "finetune"
if str(FINETUNE_ROOT) not in sys.path:
    sys.path.insert(0, str(FINETUNE_ROOT))

from mmseg.registry import DATASETS, MODELS  # noqa: E402
from submission_utils import raster_to_geojson  # noqa: E402


DEFAULT_CONFIG = (
    REPO_ROOT
    / "SkySensePlusPlus"
    / "finetune"
    / "configs"
    / "makeathon_s1s2_temporal.py"
)
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "SkySensePlusPlus"
    / "work_dirs"
    / "makeathon_s1s2_temporal"
    / "best_posIoU_thr020_iter_5000.pth"
)
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "skysense_mmseg_union"


@dataclass
class TileAccumulator:
    tile_id: str
    reference_path: Path
    profile: dict[str, Any]
    union_prob: np.ndarray
    yearly_stats: dict[str, dict[str, float | int]] = field(default_factory=dict)
    weak_union_target: np.ndarray | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run SkySense++ makeathon inference over all tiles, save tile-level "
            "union masks/polygons, and compute train weak-label union IoU."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "data" / "makeathon-challenge",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=[2021, 2022, 2023, 2024, 2025],
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--min-area-ha", type=float, default=0.5)
    parser.add_argument("--save-train-outputs", action="store_true")
    parser.add_argument("--save-yearly", action="store_true")
    return parser.parse_args()


def load_cfg(config_path: Path, data_root: Path, tile_batch_size: int) -> Config:
    cfg = Config.fromfile(str(config_path))
    custom_imports = cfg.get("custom_imports")
    if custom_imports:
        import_modules_from_strings(**custom_imports)
    init_default_scope(cfg.get("default_scope", "mmseg"))

    cfg.data_root = str(data_root)
    cfg.model = copy.deepcopy(cfg.model)
    cfg.model["s1_backbone"]["init_cfg"] = None
    cfg.model["s2_backbone"]["init_cfg"] = None
    cfg.model["temporal_fusion"]["init_cfg"] = None
    cfg.model["decode_head"]["threshold"] = 0.5
    cfg.model.setdefault("test_cfg", {})
    cfg.model["test_cfg"]["tile_batch_size"] = int(tile_batch_size)
    return cfg


def build_dataset(cfg: Config, split: str, years: list[int]):
    dataset_cfg = copy.deepcopy(cfg.test_dataloader["dataset"])
    dataset_cfg["data_root"] = str(cfg.data_root)
    dataset_cfg["split"] = split
    dataset_cfg["years"] = tuple(int(year) for year in years)
    dataset_cfg["test_mode"] = True
    dataset_cfg["pipeline"] = copy.deepcopy(cfg.test_pipeline)
    return DATASETS.build(dataset_cfg)


def build_model(cfg: Config, checkpoint_path: Path, device: torch.device):
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    model.to(device)
    model.eval()
    return model


def write_raster(
    array: np.ndarray,
    reference_profile: dict[str, Any],
    output_path: Path,
    dtype: str,
    nodata: float | int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = reference_profile.copy()
    profile.update(count=1, dtype=dtype, nodata=nodata, compress="deflate")
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array.astype(dtype, copy=False), 1)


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


def prepare_accumulator(tile_id: str, reference_path: Path) -> TileAccumulator:
    with rasterio.open(reference_path) as src:
        profile = src.profile.copy()
        union_prob = np.zeros((src.height, src.width), dtype=np.float32)
    return TileAccumulator(
        tile_id=tile_id,
        reference_path=reference_path,
        profile=profile,
        union_prob=union_prob,
    )


def predict_probability(
    model: torch.nn.Module,
    sample: dict[str, Any],
) -> np.ndarray:
    batch = {
        "inputs": [sample["inputs"]],
        "data_samples": [sample["data_samples"]],
    }
    with torch.no_grad():
        processed = model.data_preprocessor(batch, training=False)
        prediction = model(
            inputs=processed["inputs"],
            data_samples=processed["data_samples"],
            mode="predict",
        )[0]
    prob = prediction.seg_logits.data.detach().cpu().numpy()
    if prob.ndim == 3:
        prob = prob.squeeze(0)
    return prob.astype(np.float32, copy=False)


def pixel_area_hectares(profile: dict[str, Any], positive_pixels: int) -> float:
    transform = profile["transform"]
    pixel_area_m2 = abs(float(transform.a * transform.e))
    return float(positive_pixels * pixel_area_m2 / 10_000.0)


def per_tile_binary_stats(pred: np.ndarray, target: np.ndarray | None) -> dict[str, float | int]:
    pred_bool = pred.astype(bool, copy=False)
    positive_pixels = int(pred_bool.sum())
    stats: dict[str, float | int] = {"positive_pixels": positive_pixels}
    if target is None:
        return stats
    target_bool = target.astype(bool, copy=False)
    tp = int(np.logical_and(pred_bool, target_bool).sum())
    fp = int(np.logical_and(pred_bool, ~target_bool).sum())
    fn = int(np.logical_and(~pred_bool, target_bool).sum())
    union = tp + fp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou = tp / union if union > 0 else 0.0
    stats.update(
        target_positive_pixels=int(target_bool.sum()),
        intersection_pixels=tp,
        union_pixels=union,
        precision=round(float(precision), 6),
        recall=round(float(recall), 6),
        union_iou=round(float(iou), 6),
    )
    return stats


def merge_geojson_features(
    tile_geojsons: dict[str, dict[str, Any]],
    output_path: Path,
    split: str,
) -> dict[str, Any]:
    features: list[dict[str, Any]] = []
    for tile_id, geojson in sorted(tile_geojsons.items()):
        for feature in geojson.get("features", []):
            feature = copy.deepcopy(feature)
            properties = feature.setdefault("properties", {})
            properties["tile_id"] = tile_id
            properties["split"] = split
            features.append(feature)
    merged = {"type": "FeatureCollection", "features": features}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged))
    return merged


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


def run_split(
    model: torch.nn.Module,
    dataset,
    split: str,
    output_dir: Path,
    threshold: float,
    min_area_ha: float,
    save_yearly: bool,
    save_outputs: bool,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    accumulators: dict[str, TileAccumulator] = {}

    iterator = tqdm(dataset, desc=f"infer-{split}", total=len(dataset))
    for sample in iterator:
        data_sample = sample["data_samples"]
        tile_id = str(data_sample.metainfo["tile_id"])
        year = int(data_sample.metainfo["year"])
        reference_path = Path(str(data_sample.metainfo["img_path"]))
        acc = accumulators.get(tile_id)
        if acc is None:
            acc = prepare_accumulator(tile_id, reference_path)
            accumulators[tile_id] = acc

        prob = predict_probability(model, sample)
        acc.union_prob = np.maximum(acc.union_prob, prob)
        acc.yearly_stats[str(year)] = {
            "mean_prob": round(float(prob.mean()), 6),
            "max_prob": round(float(prob.max()), 6),
            "positive_pixels": int((prob >= threshold).sum()),
        }

        teacher_labels = getattr(data_sample, "teacher_labels", None)
        if split == "train" and teacher_labels is not None:
            target_year = teacher_labels.data.detach().cpu().numpy()
            target_union = (target_year > 0).any(axis=0)
            if acc.weak_union_target is None:
                acc.weak_union_target = target_union.astype(bool, copy=True)
            else:
                acc.weak_union_target |= target_union.astype(bool, copy=False)

        if save_outputs and save_yearly:
            year_prob_path = output_dir / "year_prob" / f"{tile_id}_{year}_prob.tif"
            year_mask_path = output_dir / "year_mask" / f"{tile_id}_{year}_mask.tif"
            write_raster(prob, acc.profile, year_prob_path, "float32", 0.0)
            write_raster((prob >= threshold).astype(np.uint8), acc.profile, year_mask_path, "uint8", 0)

    tile_geojsons: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    totals = {"tp": 0, "fp": 0, "fn": 0}
    tile_summaries: dict[str, Any] = {}

    for tile_id, acc in sorted(accumulators.items()):
        union_binary = (acc.union_prob >= threshold).astype(np.uint8)
        stats = per_tile_binary_stats(union_binary, acc.weak_union_target)
        stats["positive_area_ha"] = round(
            pixel_area_hectares(acc.profile, int(stats["positive_pixels"])),
            4,
        )
        stats["tile_id"] = tile_id
        stats["polygon_count"] = 0
        stats["yearly"] = acc.yearly_stats

        if save_outputs:
            prob_path = output_dir / "union_prob" / f"{tile_id}_union_prob.tif"
            mask_path = output_dir / "union_mask" / f"{tile_id}_union_mask.tif"
            polygon_path = output_dir / "polygons" / f"{tile_id}_union.geojson"
            write_raster(acc.union_prob, acc.profile, prob_path, "float32", 0.0)
            write_raster(union_binary, acc.profile, mask_path, "uint8", 0)
            tile_geojson = raster_to_geojson_allow_empty(mask_path, polygon_path, min_area_ha)
            tile_geojsons[tile_id] = tile_geojson
            stats["polygon_count"] = len(tile_geojson.get("features", []))

            if acc.weak_union_target is not None:
                target_path = output_dir / "weak_union_target" / f"{tile_id}_weak_union_target.tif"
                write_raster(acc.weak_union_target.astype(np.uint8), acc.profile, target_path, "uint8", 0)

        if acc.weak_union_target is not None:
            tp = int(stats["intersection_pixels"])
            union = int(stats["union_pixels"])
            target_pos = int(stats["target_positive_pixels"])
            pred_pos = int(stats["positive_pixels"])
            totals["tp"] += tp
            totals["fp"] += max(pred_pos - tp, 0)
            totals["fn"] += max(target_pos - tp, 0)

        summary_rows.append(
            {
                key: value
                for key, value in stats.items()
                if key != "yearly"
            }
        )
        tile_summaries[tile_id] = stats

    merged_geojson_path = output_dir / f"all_{split}_union.geojson"
    merged_geojson = merge_geojson_features(tile_geojsons, merged_geojson_path, split)
    write_summary_csv(summary_rows, output_dir / f"{split}_summary.csv")

    global_metrics: dict[str, Any] = {
        "num_tiles": len(accumulators),
        "num_polygons": len(merged_geojson.get("features", [])),
        "threshold": threshold,
    }
    tp = totals["tp"]
    fp = totals["fp"]
    fn = totals["fn"]
    union = tp + fp + fn
    if union > 0:
        global_metrics["weak_label_union_iou"] = round(float(tp / union), 6)
        global_metrics["weak_label_precision"] = round(float(tp / (tp + fp)), 6) if (tp + fp) > 0 else 0.0
        global_metrics["weak_label_recall"] = round(float(tp / (tp + fn)), 6) if (tp + fn) > 0 else 0.0
        global_metrics["intersection_pixels"] = tp
        global_metrics["union_pixels"] = union

    summary = {
        "split": split,
        "threshold": threshold,
        "tile_ids": sorted(accumulators.keys()),
        "global_metrics": global_metrics,
        "tiles": tile_summaries,
        "merged_geojson_path": str(merged_geojson_path),
    }
    summary_path = output_dir / f"{split}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def checkpoint_run_dir(output_root: Path, checkpoint_path: Path, threshold: float) -> Path:
    threshold_key = f"thr{int(round(threshold * 100)):03d}"
    return output_root / f"{checkpoint_path.stem}_{threshold_key}"


def main() -> None:
    args = parse_args()
    cfg = load_cfg(args.config, args.data_root, args.tile_batch_size)
    device = torch.device(args.device)
    model = build_model(cfg, args.checkpoint, device)

    run_dir = checkpoint_run_dir(args.output_root, args.checkpoint, args.threshold)
    run_dir.mkdir(parents=True, exist_ok=True)

    test_dataset = build_dataset(cfg, split="test", years=args.years)
    test_summary = run_split(
        model=model,
        dataset=test_dataset,
        split="test",
        output_dir=run_dir / "test",
        threshold=float(args.threshold),
        min_area_ha=float(args.min_area_ha),
        save_yearly=bool(args.save_yearly),
        save_outputs=True,
    )

    train_dataset = build_dataset(cfg, split="train", years=args.years)
    train_summary = run_split(
        model=model,
        dataset=train_dataset,
        split="train",
        output_dir=run_dir / "train",
        threshold=float(args.threshold),
        min_area_ha=float(args.min_area_ha),
        save_yearly=bool(args.save_yearly),
        save_outputs=bool(args.save_train_outputs),
    )

    manifest = {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "device": str(device),
        "years": [int(year) for year in args.years],
        "threshold": float(args.threshold),
        "tile_batch_size": int(args.tile_batch_size),
        "test_summary": test_summary,
        "train_summary": train_summary,
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(
        {
            "run_dir": str(run_dir),
            "test_tiles": test_summary["tile_ids"],
            "test_polygons": test_summary["global_metrics"]["num_polygons"],
            "train_weak_union_iou": train_summary["global_metrics"].get("weak_label_union_iou"),
            "manifest_path": str(manifest_path),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
