"""Training CLI for the deforestation framework."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import DataConfig, ModelConfig, TrainConfig
from .dataset import DeforestationDataset
from .losses import DeforestationLoss, consistency_mse
from .model import DualBranchDeforestationModel


def _tensor_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def _flip_tensor(value: torch.Tensor, hflip: bool, vflip: bool) -> torch.Tensor:
    if hflip:
        value = torch.flip(value, dims=(-1,))
    if vflip:
        value = torch.flip(value, dims=(-2,))
    return value


def random_spatial_view(
    batch: dict[str, object],
) -> tuple[dict[str, object], Callable[[torch.Tensor], torch.Tensor]]:
    """Apply random flips and return a function that maps logits back."""

    hflip = bool(torch.rand(()) > 0.5)
    vflip = bool(torch.rand(()) > 0.5)
    out: dict[str, object] = {}
    spatial_keys = {
        "aef",
        "temporal",
        "year_target",
        "year_weight",
        "month_target",
        "month_weight",
        "teacher_stack",
    }
    for key, value in batch.items():
        if torch.is_tensor(value) and key in spatial_keys:
            out[key] = _flip_tensor(value, hflip, vflip)
        else:
            out[key] = value

    def inverse(logits: torch.Tensor) -> torch.Tensor:
        return _flip_tensor(logits, hflip, vflip)

    return out, inverse


def train_one_epoch(
    model: DualBranchDeforestationModel,
    loader: DataLoader,
    criterion: DeforestationLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    amp: bool,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "year": 0.0, "month": 0.0, "consistency": 0.0}
    count = 0
    for batch in tqdm(loader, desc="train", leave=False):
        batch = _tensor_to_device(batch, device)
        view, inverse_view = random_spatial_view(batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            outputs = model(view["aef"], view["temporal"])
            loss_dict = criterion(outputs, view)
            if criterion.mu_consistency > 0:
                other_view, inverse_other = random_spatial_view(batch)
                other_outputs = model(other_view["aef"], other_view["temporal"])
                consistency = consistency_mse(
                    inverse_view(outputs["year_logits"]),
                    inverse_other(other_outputs["year_logits"]),
                    batch["year_weight"],
                )
                loss = loss_dict["loss"] + criterion.mu_consistency * consistency
            else:
                consistency = outputs["year_logits"].new_zeros(())
                loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = int(view["aef"].shape[0])
        totals["loss"] += float(loss.detach()) * batch_size
        totals["year"] += float(loss_dict["year"]) * batch_size
        totals["month"] += float(loss_dict["month"]) * batch_size
        totals["consistency"] += float(consistency.detach()) * batch_size
        count += batch_size
    return {key: value / max(count, 1) for key, value in totals.items()}


@torch.no_grad()
def validate(
    model: DualBranchDeforestationModel,
    loader: DataLoader,
    criterion: DeforestationLoss,
    device: torch.device,
    amp: bool,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "year": 0.0, "month": 0.0, "consistency": 0.0}
    count = 0
    for batch in tqdm(loader, desc="valid", leave=False):
        batch = _tensor_to_device(batch, device)
        with torch.cuda.amp.autocast(enabled=amp):
            outputs = model(batch["aef"], batch["temporal"])
            loss_dict = criterion(outputs, batch)
        batch_size = int(batch["aef"].shape[0])
        for key in totals:
            totals[key] += float(loss_dict[key]) * batch_size
        count += batch_size
    return {key: value / max(count, 1) for key, value in totals.items()}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the dual-branch deforestation model")
    parser.add_argument("--data-root", type=Path, default=Path("data/makeathon-challenge"))
    parser.add_argument("--years", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--patches-per-tile-year", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deforestation"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--conv-aef-encoder", action="store_true")
    parser.add_argument("--no-pretrained-swin", action="store_true")
    parser.add_argument("--clay-checkpoint", type=Path, default=None)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    data_config = DataConfig(
        root=args.data_root,
        split="train",
        years=tuple(args.years),
        patch_size=args.patch_size,
        patches_per_tile_year=args.patches_per_tile_year,
    )
    train_config = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        amp=not args.no_amp,
        output_dir=args.output_dir,
    )

    dataset = DeforestationDataset(data_config, training=True)
    loader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    model_config = ModelConfig(
        aef_channels=dataset.aef_channels,
        temporal_channels=dataset.temporal_channels,
        use_swin=not args.conv_aef_encoder,
        pretrained_swin=not args.no_pretrained_swin,
        clay_checkpoint=args.clay_checkpoint,
    )
    device = torch.device(args.device)
    model = DualBranchDeforestationModel(model_config).to(device)
    criterion = DeforestationLoss(
        focal_alpha=train_config.focal_alpha,
        focal_gamma=train_config.focal_gamma,
        lambda_month=train_config.lambda_month,
        mu_consistency=train_config.mu_consistency,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=train_config.amp and device.type == "cuda")

    train_config.output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    for epoch in range(1, train_config.epochs + 1):
        metrics = train_one_epoch(
            model=model,
            loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp=train_config.amp and device.type == "cuda",
        )
        print(
            f"epoch={epoch:03d} "
            f"loss={metrics['loss']:.4f} year={metrics['year']:.4f} "
            f"month={metrics['month']:.4f} consistency={metrics['consistency']:.4f}"
        )
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "data_config": asdict(data_config),
            "model_config": asdict(model_config),
            "train_config": asdict(train_config),
            "metrics": metrics,
        }
        torch.save(checkpoint, train_config.output_dir / "checkpoint_last.pt")
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            torch.save(checkpoint, train_config.output_dir / "checkpoint_best.pt")


if __name__ == "__main__":
    main()
