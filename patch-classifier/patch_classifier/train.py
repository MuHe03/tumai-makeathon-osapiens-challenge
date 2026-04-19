"""Training entry point."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .config import Config, config_to_dict, load_config
from .cache import CachedPatchDataset, MultiCachedPatchDataset
from .dataset import PseudoLabelPatchDataset
from .metrics import MetricAccumulator, binary_metrics
from .model import MultimodalPatchClassifier
from .splits import split_tiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the multimodal patch classifier.")
    parser.add_argument("--config", default="configs/resnet18_bilstm.yaml", help="Path to YAML config.")
    parser.add_argument("--data-root", default=None, help="Override data root.")
    parser.add_argument("--output-dir", default=None, help="Override output root directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Use only N metadata tiles.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Limit train samples after per-epoch balancing.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Limit val samples after indexing.")
    parser.add_argument("--use-cache", action="store_true", help="Train from preprocessed patch cache.")
    parser.add_argument("--cache-dir", default=None, help="Override preprocessed patch cache root.")
    parser.add_argument("--dry-run", action="store_true", help="Build data and run one forward/backward-free batch.")
    return parser.parse_args()


def setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend)
    return distributed, rank, local_rank, world_size


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def main_print(*args, **kwargs) -> None:
    if is_main_process():
        print(*args, **kwargs)


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.data_root is not None:
        config.data.root = args.data_root
    if args.output_dir is not None:
        config.train.output_dir = args.output_dir
    if args.epochs is not None:
        config.train.epochs = args.epochs
    if args.batch_size is not None:
        config.train.batch_size = args.batch_size
    if args.max_tiles is not None:
        config.data.max_tiles = args.max_tiles
    if args.use_cache:
        config.data.use_cache = True
    if args.cache_dir is not None:
        config.data.cache_dir = args.cache_dir
    return config


def sanitize_run_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    return name.strip("._-") or "model"


def build_run_output_dir(config: Config) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{sanitize_run_name(config.model.architecture)}_{timestamp}"
    return Path(config.train.output_dir) / run_name


def resolve_run_output_dir(config: Config, distributed: bool) -> Path:
    output_dir: Path | None = build_run_output_dir(config) if is_main_process() else None
    if distributed:
        payload = [str(output_dir) if output_dir is not None else None]
        dist.broadcast_object_list(payload, src=0)
        output_dir = Path(str(payload[0]))
    if output_dir is None:
        raise RuntimeError("Failed to resolve output directory.")
    return output_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_cache_roots(cache_dir: str) -> list[Path]:
    return [Path(part.strip()) for part in cache_dir.split(",") if part.strip()]


def build_cached_dataset(
    config: Config,
    cache_roots: list[Path],
    split_name: str,
    *,
    training: bool,
    max_samples: int | None,
):
    datasets = [
        CachedPatchDataset(
            config.data,
            config.model,
            cache_root / split_name,
            training=training,
            max_samples=max_samples,
        )
        for cache_root in cache_roots
        if (cache_root / split_name).exists()
    ]
    if not datasets:
        return None
    if len(datasets) == 1:
        return datasets[0]
    return MultiCachedPatchDataset(datasets)


def move_batch(batch: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    keys = ("s1", "s2", "aef", "s1_mask", "s2_mask", "label", "sample_weight")
    return {key: batch[key].to(device, non_blocking=True) for key in keys}  # type: ignore[index]


def forward_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    criterion: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = model(batch["s1"], batch["s2"], batch["aef"], batch["s1_mask"], batch["s2_mask"])
    loss_values = criterion(logits, batch["label"])
    weights = batch["sample_weight"].to(dtype=loss_values.dtype)
    loss = (loss_values * weights).sum() / weights.sum().clamp_min(1e-6)
    return logits, loss


def run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    use_amp: bool,
    grad_clip_norm: float | None,
) -> dict[str, float]:
    model.train()
    metrics = MetricAccumulator()
    pbar = tqdm(loader, desc="train", leave=False, disable=not is_main_process())
    for raw_batch in pbar:
        batch = move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits, loss = forward_loss(model, batch, criterion)
        scaler.scale(loss).backward()
        if grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        metrics.update(logits, batch["label"], loss)
        if is_main_process():
            pbar.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
    return compute_epoch_metrics(metrics)


@torch.no_grad()
def run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    metrics = MetricAccumulator()
    for raw_batch in tqdm(loader, desc="val", leave=False, disable=not is_main_process()):
        batch = move_batch(raw_batch, device)
        logits, loss = forward_loss(model, batch, criterion)
        metrics.update(logits, batch["label"], loss)
    return compute_epoch_metrics(metrics)


def compute_epoch_metrics(metrics: MetricAccumulator, threshold: float = 0.5) -> dict[str, float]:
    if not dist.is_initialized():
        return metrics.compute(threshold=threshold)

    labels = np.concatenate(metrics.labels, axis=0) if metrics.labels else np.empty(0, dtype=np.float32)
    scores = np.concatenate(metrics.scores, axis=0) if metrics.scores else np.empty(0, dtype=np.float32)
    local_payload = {
        "loss_sum": metrics.loss_sum,
        "count": metrics.count,
        "labels": labels,
        "scores": scores,
    }
    gathered: list[dict[str, object] | None] = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, local_payload)

    result: dict[str, float] | None = None
    if is_main_process():
        total_count = int(sum(int(item["count"]) for item in gathered if item is not None))
        total_loss = float(sum(float(item["loss_sum"]) for item in gathered if item is not None))
        all_labels = np.concatenate([item["labels"] for item in gathered if item is not None and len(item["labels"])])  # type: ignore[arg-type]
        all_scores = np.concatenate([item["scores"] for item in gathered if item is not None and len(item["scores"])])  # type: ignore[arg-type]
        result = binary_metrics(all_labels, all_scores, threshold=threshold)
        result["loss"] = total_loss / max(total_count, 1)
        result["count"] = float(total_count)

    obj: list[dict[str, float] | None] = [result]
    dist.broadcast_object_list(obj, src=0)
    return obj[0] or {}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Config,
    metrics: dict[str, float],
) -> None:
    if not is_main_process():
        return
    state_model = model.module if isinstance(model, DistributedDataParallel) else model
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": state_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config_to_dict(config),
            "metrics": metrics,
        },
        path,
    )


def format_metrics(prefix: str, metrics: dict[str, float]) -> str:
    keys = ("loss", "f1", "iou", "precision", "recall", "auroc", "count")
    parts = []
    for key in keys:
        if key in metrics:
            value = metrics[key]
            parts.append(f"{key}={value:.4f}" if math.isfinite(value) else f"{key}=nan")
    return f"{prefix}: " + " ".join(parts)


def main() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed()
    try:
        config = apply_overrides(load_config(args.config), args)
        set_seed(config.data.seed + rank)
        output_dir = resolve_run_output_dir(config, distributed)
        config.train.output_dir = str(output_dir)
        if is_main_process():
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "config.json").open("w") as f:
                json.dump(config_to_dict(config), f, indent=2)
        if distributed:
            dist.barrier()

        train_tiles, val_tiles = split_tiles(config)
        main_print(f"distributed: {distributed} | world_size: {world_size}")
        main_print(f"output dir: {output_dir}")
        main_print(f"train tiles: {len(train_tiles)} | val tiles: {len(val_tiles)}")

        if config.data.use_cache:
            cache_roots = parse_cache_roots(config.data.cache_dir)
            main_print(f"using preprocessed cache: {', '.join(str(path) for path in cache_roots)}")
            train_dataset = build_cached_dataset(
                config,
                cache_roots,
                "train",
                training=True,
                max_samples=args.max_train_samples,
            )
            if train_dataset is None:
                raise FileNotFoundError(f"No train cache found under: {cache_roots}")
            val_dataset = build_cached_dataset(
                config,
                cache_roots,
                "val",
                training=False,
                max_samples=args.max_val_samples,
            )
        else:
            train_dataset = PseudoLabelPatchDataset(
                config.data,
                config.model,
                tile_ids=train_tiles,
                training=True,
                max_samples=args.max_train_samples,
            )
            val_dataset = PseudoLabelPatchDataset(
                config.data,
                config.model,
                tile_ids=val_tiles,
                training=False,
                max_samples=args.max_val_samples,
            ) if val_tiles else None

        if len(train_dataset) == 0:
            if val_tiles:
                main_print("no samples in the initial train tile split; retrying with train+val tiles for this run")
                train_tiles = train_tiles + val_tiles
                val_tiles = []
                if config.data.use_cache:
                    raise RuntimeError("Cached train split contains zero samples. Rebuild the patch cache.")
                train_dataset = PseudoLabelPatchDataset(
                    config.data,
                    config.model,
                    tile_ids=train_tiles,
                    training=True,
                    max_samples=args.max_train_samples,
                )
                val_dataset = None
            if len(train_dataset) == 0:
                raise RuntimeError(
                    "No training samples were indexed. Check thresholds, years, AEF nan filtering, and data root."
                )
        if val_dataset is not None and len(val_dataset) == 0:
            main_print("validation split indexed zero samples; continuing without validation")
            val_dataset = None

        base_pos, base_neg = train_dataset.base_class_counts()
        pos, neg = train_dataset.class_counts()
        pos_weight = float(neg / max(pos, 1))
        main_print(f"train base pool: pos={base_pos} neg={base_neg}")
        main_print(f"train epoch samples: {len(train_dataset)} | pos={pos} neg={neg} pos_weight={pos_weight:.3f}")
        if val_dataset is not None:
            vpos, vneg = val_dataset.class_counts()
            main_print(f"val samples: {len(val_dataset)} | pos={vpos} neg={vneg}")

        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False) if distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False) if distributed and val_dataset else None
        loader_kwargs = {
            "batch_size": config.train.batch_size,
            "num_workers": config.train.num_workers,
            "pin_memory": torch.cuda.is_available(),
        }
        train_loader = DataLoader(
            train_dataset,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            drop_last=False,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            shuffle=False,
            sampler=val_sampler,
            drop_last=False,
            **loader_kwargs,
        ) if val_dataset else None

        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}" if distributed else "cuda")
        else:
            device = torch.device("cpu")
        model = MultimodalPatchClassifier(config.model).to(device)
        if distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
            )
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device), reduction="none")
        use_amp = bool(config.train.amp and device.type == "cuda")
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        if args.dry_run:
            batch = move_batch(next(iter(train_loader)), device)
            with torch.no_grad():
                logits, loss = forward_loss(model, batch, criterion)
            main_print(f"dry-run batch logits={tuple(logits.shape)} loss={float(loss):.4f}")
            return

        best_score = -float("inf")
        bad_epochs = 0
        history_path = output_dir / "metrics.jsonl"
        for epoch in range(1, config.train.epochs + 1):
            main_print(f"epoch {epoch}/{config.train.epochs}")
            train_dataset.set_epoch(epoch)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            train_metrics = run_train_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                scaler,
                use_amp,
                config.train.grad_clip_norm,
            )
            if val_loader is not None:
                val_metrics = run_eval_epoch(model, val_loader, criterion, device)
            else:
                val_metrics = train_metrics

            main_print(format_metrics("train", train_metrics))
            main_print(format_metrics("val", val_metrics))
            if is_main_process():
                record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
                with history_path.open("a") as f:
                    f.write(json.dumps(record) + "\n")

            save_checkpoint(output_dir / "last.pt", model, optimizer, epoch, config, val_metrics)
            score = val_metrics.get(config.train.monitor, float("nan"))
            score = score if math.isfinite(score) else -float("inf")
            stop_now = False
            if score > best_score:
                best_score = score
                bad_epochs = 0
                save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, config, val_metrics)
            else:
                bad_epochs += 1
                if config.train.patience is not None and bad_epochs >= config.train.patience:
                    stop_now = True
                    main_print(f"early stopping after {bad_epochs} epochs without {config.train.monitor} improvement")
            if distributed:
                stop_tensor = torch.tensor(int(stop_now), device=device)
                dist.broadcast(stop_tensor, src=0)
                stop_now = bool(stop_tensor.item())
            if stop_now:
                break
    finally:
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
