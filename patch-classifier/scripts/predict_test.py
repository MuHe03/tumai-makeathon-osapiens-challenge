#!/usr/bin/env python3
"""Run test inference across years and build merged submission artifacts."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from rasterio.windows import Window
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHALLENGE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(CHALLENGE_ROOT))

from submission_utils import raster_to_geojson  # noqa: E402

from patch_classifier.config import load_config  # noqa: E402
from patch_classifier.dataset import PatchReader  # noqa: E402
from patch_classifier.model import MultimodalPatchClassifier  # noqa: E402
from patch_classifier.raster import (  # noqa: E402
    aef_path,
    full_grid,
    load_tile_ids,
    read_reprojected,
    read_window,
    reference_s2_path,
    s1_paths,
    s2_path,
    valid_fraction,
)


YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
DEFAULT_MODELS = ["resnet18_bilstm", "swin_light_bilstm"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict test split for 2020-2025 and merge years.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--years", nargs="+", type=int, default=YEARS)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("output"))
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Use an exact checkpoint for all requested models.")
    parser.add_argument("--output-root", type=Path, default=Path("output/test_submission_full"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--tile", action="append", default=None)
    parser.add_argument("--min-area-ha", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-geojson", action="store_true")
    parser.add_argument("--geojson-only", action="store_true", help="Build submission GeoJSON from existing merged masks.")
    parser.add_argument("--batch-years", action="store_true", help="Run all requested years for each tile in the same forward batches.")
    parser.add_argument(
        "--canonical-reference",
        action="store_true",
        help="With --batch-years, force all years of a tile onto the same largest S2 reference grid.",
    )
    return parser.parse_args()


def latest_checkpoint(checkpoint_root: Path, architecture: str) -> Path:
    paths = sorted(
        checkpoint_root.glob(f"{architecture}_*/best.pt"),
        key=lambda path: path.stat().st_mtime,
    )
    if not paths:
        raise FileNotFoundError(f"No best.pt found for {architecture!r} under {checkpoint_root}")
    return paths[-1]


def move_inputs(batch: dict[str, object], device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        batch["s1"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s2"].to(device, non_blocking=True),  # type: ignore[index]
        batch["aef"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s1_mask"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s2_mask"].to(device, non_blocking=True),  # type: ignore[index]
    )


def init_tile_maps(data_root: str, split: str, tile_ids: list[str], year: int) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    maps: dict[str, np.ndarray] = {}
    profiles: dict[str, dict] = {}
    for tile_id in tile_ids:
        ref = reference_s2_path(data_root, split, tile_id, year)
        if ref is None:
            continue
        grid = full_grid(ref)
        maps[tile_id] = np.full((grid.height, grid.width), np.nan, dtype="float32")
        with rasterio.open(ref) as src:
            profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=np.nan)
        profiles[tile_id] = profile
    return maps, profiles


def canonical_s2_reference(data_root: str, split: str, tile_id: str, years: list[int]) -> Path | None:
    folder = Path(data_root) / "sentinel-2" / split / f"{tile_id}__s2_l2a"
    candidates: list[tuple[int, Path]] = []
    for year in years:
        for month in range(1, 13):
            path = folder / f"{tile_id}__s2_l2a_{year}_{month}.tif"
            if not path.exists():
                continue
            with rasterio.open(path) as src:
                candidates.append((int(src.width) * int(src.height), path))
    if not candidates:
        return reference_s2_path(data_root, split, tile_id, years[0])
    return max(candidates, key=lambda item: item[0])[1]


def read_full_tile_year(config, split: str, tile_id: str, year: int, reference_override: Path | None = None) -> tuple[dict[str, np.ndarray], dict]:
    reference = reference_override or reference_s2_path(config.data.root, split, tile_id, year)
    if reference is None:
        raise FileNotFoundError(f"No Sentinel-2 reference for tile={tile_id}, year={year}, split={split}")
    grid = full_grid(reference)
    window = Window(0, 0, grid.width, grid.height)
    profile: dict
    with rasterio.open(reference) as src:
        profile = src.profile.copy()

    s2_frames: list[np.ndarray] = []
    s2_mask = np.zeros(12, dtype="float32")
    s2_indexes = list(range(1, int(config.model.s2_channels) + 1))
    for month in range(1, 13):
        path = s2_path(config.data.root, split, tile_id, year, month)
        data = read_window(path, window, s2_indexes, int(config.model.s2_channels), fill_value=0.0)
        if valid_fraction(data, nodata_zero=True) >= float(config.data.min_valid_fraction):
            data = np.clip(data / 10000.0, 0.0, 1.0)
            data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0)
            s2_mask[month - 1] = 1.0
        else:
            data = np.zeros_like(data, dtype="float32")
        s2_frames.append(data.astype("float32", copy=False))

    s1_frames: list[np.ndarray] = []
    s1_mask = np.zeros(12, dtype="float32")
    s1_channels = int(config.model.s1_channels)
    for month in range(1, 13):
        paths = s1_paths(config.data.root, split, tile_id, year, month)
        if not paths:
            s1_frames.append(np.zeros((s1_channels, grid.height, grid.width), dtype="float32"))
            continue
        arrays = [
            read_reprojected(
                path,
                grid,
                list(range(1, s1_channels + 1)),
                s1_channels,
                Resampling.bilinear,
                fill_value=np.nan,
            )
            for path in paths
        ]
        stack = np.stack(arrays, axis=0).astype("float32")
        finite = np.isfinite(stack)
        counts = finite.sum(axis=0)
        summed = np.where(finite, stack, 0.0).sum(axis=0)
        data = np.divide(summed, counts, out=np.full_like(summed, np.nan), where=counts > 0)
        if valid_fraction(data, nodata_zero=False) >= float(config.data.min_valid_fraction):
            data = PatchReader._normalise_s1(data)
            s1_mask[month - 1] = 1.0
        else:
            data = np.zeros((s1_channels, grid.height, grid.width), dtype="float32")
        s1_frames.append(data.astype("float32", copy=False))

    aef = read_reprojected(
        aef_path(config.data.root, split, tile_id, year),
        grid,
        list(range(1, int(config.model.aef_channels) + 1)),
        int(config.model.aef_channels),
        Resampling.bilinear,
        fill_value=np.nan,
    )
    aef = np.clip(np.nan_to_num(aef, nan=0.0, posinf=0.0, neginf=0.0), -5.0, 5.0).astype("float32", copy=False)
    profile.update(count=1, dtype="float32", nodata=np.nan)
    return {
        "s1": np.stack(s1_frames, axis=0).astype("float32"),
        "s2": np.stack(s2_frames, axis=0).astype("float32"),
        "aef": aef,
        "s1_mask": s1_mask,
        "s2_mask": s2_mask,
    }, profile


def center_batches(height: int, width: int, patch_size: int, stride: int, batch_size: int):
    margin = patch_size // 2
    rows = np.arange(margin, height - margin, stride, dtype=np.int32)
    cols = np.arange(margin, width - margin, stride, dtype=np.int32)
    row_grid, col_grid = np.meshgrid(rows, cols, indexing="ij")
    flat_rows = row_grid.reshape(-1)
    flat_cols = col_grid.reshape(-1)
    for start in range(0, len(flat_rows), batch_size):
        end = min(start + batch_size, len(flat_rows))
        yield flat_rows[start:end], flat_cols[start:end]


def extract_temporal_patches(array: np.ndarray, rows: np.ndarray, cols: np.ndarray, patch_size: int) -> np.ndarray:
    margin = patch_size // 2
    offsets = np.arange(-margin, margin + 1, dtype=np.int32)
    rr = rows[:, None, None] + offsets[None, :, None]
    cc = cols[:, None, None] + offsets[None, None, :]
    patches = array[..., rr, cc]
    return np.ascontiguousarray(np.moveaxis(patches, 2, 0))


def extract_static_patches(array: np.ndarray, rows: np.ndarray, cols: np.ndarray, patch_size: int) -> np.ndarray:
    margin = patch_size // 2
    offsets = np.arange(-margin, margin + 1, dtype=np.int32)
    rr = rows[:, None, None] + offsets[None, :, None]
    cc = cols[:, None, None] + offsets[None, None, :]
    patches = array[..., rr, cc]
    return np.ascontiguousarray(np.moveaxis(patches, 1, 0))


def infer_full_tile_year(
    model: torch.nn.Module,
    full_inputs: dict[str, np.ndarray],
    config,
    stride: int,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> np.ndarray:
    height, width = full_inputs["aef"].shape[-2:]
    prob_map = np.full((height, width), np.nan, dtype="float32")
    patch_size = int(config.data.patch_size)
    s1_mask_base = torch.from_numpy(full_inputs["s1_mask"]).to(device)
    s2_mask_base = torch.from_numpy(full_inputs["s2_mask"]).to(device)
    total = ((height - 2 * (patch_size // 2) + stride - 1) // stride) * ((width - 2 * (patch_size // 2) + stride - 1) // stride)

    with torch.no_grad():
        pbar = tqdm(center_batches(height, width, patch_size, stride, batch_size), total=(total + batch_size - 1) // batch_size, desc=desc)
        for rows, cols in pbar:
            s1 = torch.from_numpy(extract_temporal_patches(full_inputs["s1"], rows, cols, patch_size)).to(device)
            s2 = torch.from_numpy(extract_temporal_patches(full_inputs["s2"], rows, cols, patch_size)).to(device)
            aef = torch.from_numpy(extract_static_patches(full_inputs["aef"], rows, cols, patch_size)).to(device)
            s1_mask = s1_mask_base.unsqueeze(0).expand(len(rows), -1)
            s2_mask = s2_mask_base.unsqueeze(0).expand(len(rows), -1)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(s1, s2, aef, s1_mask, s2_mask)
            probs = torch.sigmoid(logits).detach().float().cpu().numpy().astype("float32")
            prob_map[rows, cols] = probs
    return prob_map


def infer_full_tile_years(
    model: torch.nn.Module,
    inputs_by_year: dict[int, dict[str, np.ndarray]],
    config,
    stride: int,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> dict[int, np.ndarray]:
    years = list(inputs_by_year)
    first_inputs = inputs_by_year[years[0]]
    height, width = first_inputs["aef"].shape[-2:]
    prob_maps = {year: np.full((height, width), np.nan, dtype="float32") for year in years}
    patch_size = int(config.data.patch_size)
    s1_masks = {year: torch.from_numpy(inputs_by_year[year]["s1_mask"]).to(device) for year in years}
    s2_masks = {year: torch.from_numpy(inputs_by_year[year]["s2_mask"]).to(device) for year in years}
    total = ((height - 2 * (patch_size // 2) + stride - 1) // stride) * ((width - 2 * (patch_size // 2) + stride - 1) // stride)

    with torch.no_grad():
        pbar = tqdm(center_batches(height, width, patch_size, stride, batch_size), total=(total + batch_size - 1) // batch_size, desc=desc)
        for rows, cols in pbar:
            s1_parts = []
            s2_parts = []
            aef_parts = []
            s1_mask_parts = []
            s2_mask_parts = []
            for year in years:
                full_inputs = inputs_by_year[year]
                s1_parts.append(extract_temporal_patches(full_inputs["s1"], rows, cols, patch_size))
                s2_parts.append(extract_temporal_patches(full_inputs["s2"], rows, cols, patch_size))
                aef_parts.append(extract_static_patches(full_inputs["aef"], rows, cols, patch_size))
                s1_mask_parts.append(s1_masks[year].unsqueeze(0).expand(len(rows), -1))
                s2_mask_parts.append(s2_masks[year].unsqueeze(0).expand(len(rows), -1))

            s1 = torch.from_numpy(np.concatenate(s1_parts, axis=0)).to(device)
            s2 = torch.from_numpy(np.concatenate(s2_parts, axis=0)).to(device)
            aef = torch.from_numpy(np.concatenate(aef_parts, axis=0)).to(device)
            s1_mask = torch.cat(s1_mask_parts, dim=0)
            s2_mask = torch.cat(s2_mask_parts, dim=0)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(s1, s2, aef, s1_mask, s2_mask)
            probs = torch.sigmoid(logits).detach().float().cpu().numpy().astype("float32")

            offset = 0
            for year in years:
                end = offset + len(rows)
                prob_maps[year][rows, cols] = probs[offset:end]
                offset = end
    return prob_maps


def merge_max(existing: np.ndarray | None, new: np.ndarray) -> np.ndarray:
    if existing is None:
        return new.copy()
    merged = np.maximum(np.nan_to_num(existing, nan=-np.inf), np.nan_to_num(new, nan=-np.inf))
    merged[~np.isfinite(merged)] = np.nan
    return merged.astype("float32", copy=False)


def same_grid(profile_a: dict, profile_b: dict, shape_a: tuple[int, int], shape_b: tuple[int, int]) -> bool:
    return (
        shape_a == shape_b
        and profile_a.get("transform") == profile_b.get("transform")
        and profile_a.get("crs") == profile_b.get("crs")
    )


def reproject_prob_to_profile(prob_map: np.ndarray, src_profile: dict, dst_profile: dict, dst_shape: tuple[int, int]) -> np.ndarray:
    dst = np.full(dst_shape, np.nan, dtype="float32")
    reproject(
        source=prob_map.astype("float32", copy=False),
        destination=dst,
        src_transform=src_profile["transform"],
        src_crs=src_profile["crs"],
        src_nodata=src_profile.get("nodata"),
        dst_transform=dst_profile["transform"],
        dst_crs=dst_profile["crs"],
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return dst


def merge_max_with_profile(
    existing: np.ndarray | None,
    existing_profile: dict | None,
    new: np.ndarray,
    new_profile: dict,
) -> tuple[np.ndarray, dict]:
    if existing is None or existing_profile is None:
        return new.copy(), new_profile
    if not same_grid(existing_profile, new_profile, existing.shape, new.shape):
        new = reproject_prob_to_profile(new, new_profile, existing_profile, existing.shape)
    return merge_max(existing, new), existing_profile


def write_prob_and_binary(prob: np.ndarray, profile: dict, prob_path: Path, binary_path: Path, threshold: float) -> None:
    prob_path.parent.mkdir(parents=True, exist_ok=True)
    binary_path.parent.mkdir(parents=True, exist_ok=True)
    prob_out = np.nan_to_num(prob, nan=0.0).astype("float32", copy=False)
    with rasterio.open(prob_path, "w", **profile) as dst:
        dst.write(prob_out, 1)

    binary = (prob_out >= threshold).astype("uint8")
    binary_profile = profile.copy()
    binary_profile.update(dtype="uint8", nodata=0)
    with rasterio.open(binary_path, "w", **binary_profile) as dst:
        dst.write(binary, 1)


def empty_feature_collection(output_path: Path | None = None) -> dict[str, Any]:
    geojson = {"type": "FeatureCollection", "features": []}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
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
    return {
        "type": "Feature",
        "geometry": feature["geometry"],
        "properties": {"time_step": None},
    }


def write_submission_geojson(model_dir: Path, min_area_ha: float) -> Path:
    merged_dir = model_dir / "merged"
    submission_dir = model_dir / "submission"
    per_tile_dir = submission_dir / "per_tile"
    summary_rows: list[dict[str, Any]] = []
    features: list[dict[str, Any]] = []

    for mask_path in sorted(merged_dir.glob("*_merged_binary.tif")):
        tile_id = mask_path.name.removesuffix("_merged_binary.tif")
        geojson_path = per_tile_dir / f"{tile_id}.geojson"
        tile_geojson = raster_to_geojson_allow_empty(mask_path, geojson_path, min_area_ha=min_area_ha)
        tile_features = tile_geojson.get("features", [])
        features.extend(normalize_feature(copy.deepcopy(feature)) for feature in tile_features)
        summary_rows.append(
            {
                "tile_id": tile_id,
                "mask_path": str(mask_path),
                "geojson_path": str(geojson_path),
                "polygon_count": len(tile_features),
            }
        )

    submission_dir.mkdir(parents=True, exist_ok=True)
    merged_path = submission_dir / "submission.geojson"
    merged_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))

    summary = {
        "num_masks": len(summary_rows),
        "num_polygons": len(features),
        "min_area_ha": min_area_ha,
        "merged_geojson_path": str(merged_path),
        "tiles": summary_rows,
    }
    (submission_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (submission_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()) if summary_rows else ["tile_id"])
        writer.writeheader()
        writer.writerows(summary_rows)
    return merged_path


def predict_model(args: argparse.Namespace, architecture: str, device: torch.device) -> dict[str, Any]:
    config_path = args.config_dir / f"{architecture}.yaml"
    config = load_config(config_path)
    if args.data_root is not None:
        config.data.root = args.data_root
    config.inference.split = args.split
    config.inference.stride = args.stride
    if args.threshold is not None:
        config.inference.threshold = args.threshold
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.num_workers is not None:
        config.train.num_workers = args.num_workers

    checkpoint_path = args.checkpoint_path or latest_checkpoint(args.checkpoint_root, architecture)
    model_dir = args.output_root / architecture
    yearly_dir = model_dir / "yearly"
    merged_dir = model_dir / "merged"
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{architecture}] checkpoint: {checkpoint_path}", flush=True)
    print(f"[{architecture}] output: {model_dir}", flush=True)
    print(f"[{architecture}] device: {device}", flush=True)
    model = MultimodalPatchClassifier(config.model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    tile_ids = args.tile or load_tile_ids(config.data.root, args.split)
    stride = int(config.inference.stride)
    threshold = float(config.inference.threshold)
    merged_maps: dict[str, np.ndarray] = {}
    merged_profiles: dict[str, dict] = {}
    year_outputs: list[dict[str, Any]] = []

    if args.batch_years:
        for tile_id in tile_ids:
            canonical_reference = (
                canonical_s2_reference(config.data.root, args.split, tile_id, [int(year) for year in args.years])
                if args.canonical_reference
                else None
            )
            inputs_by_year: dict[int, dict[str, np.ndarray]] = {}
            profiles_by_year: dict[int, dict] = {}
            for year in args.years:
                print(f"[{architecture}] loading full tile-year tile={tile_id} year={year}", flush=True)
                full_inputs, profile = read_full_tile_year(config, args.split, tile_id, int(year), reference_override=canonical_reference)
                inputs_by_year[int(year)] = full_inputs
                profiles_by_year[int(year)] = profile
            print(f"[{architecture}] infer full slide tile={tile_id} years={list(inputs_by_year)} stride={stride}", flush=True)
            prob_maps = infer_full_tile_years(
                model,
                inputs_by_year,
                config,
                stride=stride,
                batch_size=config.train.batch_size,
                device=device,
                desc=f"{architecture} {tile_id} years",
            )
            for year, prob_map in prob_maps.items():
                profile = profiles_by_year[year]
                prob_path = yearly_dir / str(year) / f"{tile_id}_{year}_prob.tif"
                binary_path = yearly_dir / str(year) / f"{tile_id}_{year}_binary.tif"
                write_prob_and_binary(prob_map, profile, prob_path, binary_path, threshold)
                merged_maps[tile_id], merged_profiles[tile_id] = merge_max_with_profile(
                    merged_maps.get(tile_id),
                    merged_profiles.get(tile_id),
                    prob_map,
                    profile,
                )
                year_outputs.append({"tile_id": tile_id, "year": int(year), "prob_path": str(prob_path), "binary_path": str(binary_path)})
    else:
        for year in args.years:
            for tile_id in tile_ids:
                print(f"[{architecture}] loading full tile-year tile={tile_id} year={year}", flush=True)
                full_inputs, profile = read_full_tile_year(config, args.split, tile_id, int(year))
                print(f"[{architecture}] infer full slide tile={tile_id} year={year} stride={stride}", flush=True)
                prob_map = infer_full_tile_year(
                    model,
                    full_inputs,
                    config,
                    stride=stride,
                    batch_size=config.train.batch_size,
                    device=device,
                    desc=f"{architecture} {tile_id} {year}",
                )
                prob_path = yearly_dir / str(year) / f"{tile_id}_{year}_prob.tif"
                binary_path = yearly_dir / str(year) / f"{tile_id}_{year}_binary.tif"
                write_prob_and_binary(prob_map, profile, prob_path, binary_path, threshold)
                merged_maps[tile_id], merged_profiles[tile_id] = merge_max_with_profile(
                    merged_maps.get(tile_id),
                    merged_profiles.get(tile_id),
                    prob_map,
                    profile,
                )
                year_outputs.append({"tile_id": tile_id, "year": int(year), "prob_path": str(prob_path), "binary_path": str(binary_path)})

    merged_outputs: list[dict[str, Any]] = []
    for tile_id, prob_map in sorted(merged_maps.items()):
        prob_path = merged_dir / f"{tile_id}_merged_prob.tif"
        binary_path = merged_dir / f"{tile_id}_merged_binary.tif"
        write_prob_and_binary(prob_map, merged_profiles[tile_id], prob_path, binary_path, threshold)
        merged_outputs.append({"tile_id": tile_id, "prob_path": str(prob_path), "binary_path": str(binary_path)})

    submission_path = None if args.no_geojson else write_submission_geojson(model_dir, args.min_area_ha)
    summary = {
        "architecture": architecture,
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_metrics": checkpoint.get("metrics"),
        "split": args.split,
        "years": list(args.years),
        "batch_years": bool(args.batch_years),
        "stride": stride,
        "threshold": threshold,
        "tile_ids": list(tile_ids),
        "year_outputs": year_outputs,
        "merged_outputs": merged_outputs,
        "submission_geojson": str(submission_path) if submission_path is not None else None,
    }
    (model_dir / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.geojson_only:
        outputs = []
        for architecture in args.models:
            model_dir = args.output_root / architecture
            submission_path = write_submission_geojson(model_dir, args.min_area_ha)
            outputs.append({"architecture": architecture, "submission_geojson": str(submission_path)})
        summary_path = args.output_root / "summary.json"
        summary_path.write_text(json.dumps(outputs, indent=2))
        print(json.dumps({"summary": str(summary_path), "models": [item["architecture"] for item in outputs]}, indent=2))
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    summaries = [predict_model(args, architecture, device) for architecture in args.models]
    summary_path = args.output_root / "summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2))
    print(json.dumps({"summary": str(summary_path), "models": [item["architecture"] for item in summaries]}, indent=2))


if __name__ == "__main__":
    main()
