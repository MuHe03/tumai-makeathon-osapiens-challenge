"""Losses for noisy weak-label deforestation training."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _normalised_masked_mean(loss: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    if weight is None:
        return loss.mean()
    weight = weight.to(dtype=loss.dtype, device=loss.device)
    while weight.ndim < loss.ndim:
        weight = weight.unsqueeze(1)
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


def focal_bce_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal BCE supporting soft, smoothed targets and zero-weight masks."""

    target = target.to(dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    pt = target * prob + (1.0 - target) * (1.0 - prob)
    alpha_t = target * alpha + (1.0 - target) * (1.0 - alpha)
    loss = alpha_t * (1.0 - pt).pow(gamma) * bce
    return _normalised_masked_mean(loss, weight)


def soft_cross_entropy(
    logits: torch.Tensor,
    target_distribution: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Soft-label cross entropy for the optional month-of-disturbance head."""

    target_distribution = target_distribution.to(dtype=logits.dtype, device=logits.device)
    log_prob = F.log_softmax(logits, dim=1)
    loss = -(target_distribution * log_prob).sum(dim=1, keepdim=True)
    return _normalised_masked_mean(loss, weight)


def consistency_mse(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Probability-space consistency regularisation between two augmentations."""

    loss = (torch.sigmoid(logits_a) - torch.sigmoid(logits_b.detach())).pow(2)
    return _normalised_masked_mean(loss, weight)


class DeforestationLoss(nn.Module):
    """Combined objective: year focal BCE + month CE + consistency."""

    def __init__(
        self,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        lambda_month: float = 0.25,
        mu_consistency: float = 0.1,
    ) -> None:
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.lambda_month = lambda_month
        self.mu_consistency = mu_consistency

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        consistency_logits: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        year_loss = focal_bce_with_logits(
            outputs["year_logits"],
            batch["year_target"],
            batch["year_weight"],
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
        )
        month_loss = soft_cross_entropy(
            outputs["month_logits"],
            batch["month_target"],
            batch["month_weight"],
        )
        if consistency_logits is None:
            consistency = outputs["year_logits"].new_zeros(())
        else:
            consistency = 0.5 * (
                consistency_mse(consistency_logits[0], consistency_logits[1], batch.get("year_weight"))
                + consistency_mse(consistency_logits[1], consistency_logits[0], batch.get("year_weight"))
            )
        total = year_loss + self.lambda_month * month_loss + self.mu_consistency * consistency
        return {
            "loss": total,
            "year": year_loss.detach(),
            "month": month_loss.detach(),
            "consistency": consistency.detach(),
        }
