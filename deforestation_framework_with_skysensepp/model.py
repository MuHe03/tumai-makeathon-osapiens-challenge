"""Dual-branch deforestation model with bottleneck cross-attention fusion."""

from __future__ import annotations

import warnings
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


def _valid_num_heads(channels: int, requested: int) -> int:
    heads = min(requested, channels)
    while heads > 1 and channels % heads != 0:
        heads -= 1
    return heads


def load_checkpoint_weights(
    module: nn.Module,
    checkpoint_path: str | Path,
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load a checkpoint into ``module`` and return missing/unexpected keys."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    state_dict = {}
    for key, value in checkpoint.items():
        clean = key
        for prefix in ("module.", "model."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        state_dict[clean] = value
    incompatible = module.load_state_dict(state_dict, strict=strict)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, out_channels), num_channels=out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(32, out_channels), num_channels=out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvPyramidEncoder(nn.Module):
    """Small convolutional fallback encoder with Swin-like feature scales."""

    def __init__(self, in_channels: int, channels: tuple[int, ...]) -> None:
        super().__init__()
        stages = []
        prev = in_channels
        for out_channels in channels:
            stages.append(ConvBlock(prev, out_channels, stride=2))
            prev = out_channels
        self.stages = nn.ModuleList(stages)
        self.out_channels = tuple(channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class TimmSwinEncoder(nn.Module):
    """Swin encoder using timm pretrained weights with a replaced patch stem."""

    def __init__(self, model_name: str, in_channels: int, pretrained: bool) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError("timm is required for the Swin AEF branch") from exc

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_channels,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )
        self.out_channels = tuple(self.model.feature_info.channels())

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = self.model(x)
        out = []
        for feature, channels in zip(features, self.out_channels):
            # Swin variants may return NHWC feature maps.
            if feature.ndim == 4 and feature.shape[1] != channels and feature.shape[-1] == channels:
                feature = feature.permute(0, 3, 1, 2).contiguous()
            out.append(feature)
        return out


class TemporalReducer(nn.Module):
    """Aggregate per-frame spatial features across the 12 monthly observations."""

    def __init__(self, channels: int, layers: int, heads: int) -> None:
        super().__init__()
        self.use_attention = layers > 0
        self.summary = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, channels), num_channels=channels),
            nn.GELU(),
        )
        if self.use_attention:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=channels,
                nhead=_valid_num_heads(channels, heads),
                dim_feedforward=channels * 4,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.month_embed = nn.Parameter(torch.zeros(1, 12, channels))
            nn.init.trunc_normal_(self.month_embed, std=0.02)
        else:
            self.encoder = None
            self.month_embed = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: B x T x C x H x W
        mean = x.mean(dim=1)
        max_value = x.amax(dim=1)
        reduced = self.summary(torch.cat([mean, max_value], dim=1))
        if not self.use_attention:
            return reduced

        batch, time, channels, height, width = x.shape
        tokens = x.permute(0, 3, 4, 1, 2).reshape(batch * height * width, time, channels)
        tokens = tokens + self.month_embed[:, :time]
        tokens = self.encoder(tokens)
        attended = tokens.mean(dim=1).reshape(batch, height, width, channels)
        attended = attended.permute(0, 3, 1, 2).contiguous()
        return reduced + attended


class TemporalPyramidEncoder(nn.Module):
    """S1/S2 monthly time-series encoder.

    The class is intentionally checkpoint-friendly: a Clay-compatible state dict
    can be loaded non-strictly through ``clay_checkpoint`` while the local
    encoder remains runnable when Clay is unavailable.
    """

    def __init__(
        self,
        in_channels: int,
        channels: tuple[int, ...],
        temporal_layers: int,
        attention_heads: int,
    ) -> None:
        super().__init__()
        self.frame_encoder = ConvPyramidEncoder(in_channels, channels)
        reducers = []
        for idx, out_channels in enumerate(channels):
            layers = temporal_layers if idx == len(channels) - 1 else 0
            reducers.append(TemporalReducer(out_channels, layers, attention_heads))
        self.reducers = nn.ModuleList(reducers)
        self.out_channels = tuple(channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # x: B x T x C x H x W
        batch, time, channels, height, width = x.shape
        frame_input = x.reshape(batch * time, channels, height, width)
        frame_features = self.frame_encoder(frame_input)
        features = []
        for feature, reducer in zip(frame_features, self.reducers):
            _, out_channels, out_h, out_w = feature.shape
            sequence = feature.reshape(batch, time, out_channels, out_h, out_w)
            features.append(reducer(sequence))
        return features


class AdaINFromCondition(nn.Module):
    """Adaptive instance normalisation driven by the AEF bottleneck token."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.style = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels * 2),
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        style = self.style(condition)
        gamma, beta = style.chunk(2, dim=1)
        gamma = gamma[..., None, None]
        beta = beta[..., None, None]
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        return (x - mean) / std * (1.0 + gamma) + beta


class BottleneckFusion(nn.Module):
    """Cross-attention, AdaIN, then concat+MLP at the encoder bottleneck."""

    def __init__(self, aef_channels: int, temporal_channels: int, fusion_channels: int, heads: int) -> None:
        super().__init__()
        self.aef_proj = nn.Conv2d(aef_channels, fusion_channels, kernel_size=1)
        self.temporal_proj = nn.Conv2d(temporal_channels, fusion_channels, kernel_size=1)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=fusion_channels,
            num_heads=_valid_num_heads(fusion_channels, heads),
            dropout=0.1,
            batch_first=True,
        )
        self.norm = nn.GroupNorm(num_groups=min(32, fusion_channels), num_channels=fusion_channels)
        self.adain = AdaINFromCondition(fusion_channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(fusion_channels * 3, fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, fusion_channels), num_channels=fusion_channels),
            nn.GELU(),
            nn.Conv2d(fusion_channels, fusion_channels, kernel_size=1),
        )

    def forward(self, temporal: torch.Tensor, aef: torch.Tensor) -> torch.Tensor:
        aef = F.interpolate(aef, size=temporal.shape[-2:], mode="bilinear", align_corners=False)
        temporal = self.temporal_proj(temporal)
        aef = self.aef_proj(aef)

        batch, channels, height, width = temporal.shape
        query = temporal.flatten(2).transpose(1, 2)
        key_value = aef.flatten(2).transpose(1, 2)
        attended, _ = self.cross_attention(query, key_value, key_value, need_weights=False)
        attended = attended.transpose(1, 2).reshape(batch, channels, height, width)
        attended = self.norm(temporal + attended)
        styled = self.adain(attended, aef)
        fused = self.mlp(torch.cat([styled, temporal, aef], dim=1))
        return fused + styled


class DecoderStage(nn.Module):
    """Upsample with residual dual-branch skip fusion."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(32, out_channels), num_channels=out_channels),
            nn.GELU(),
        )
        self.input_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.block = ConvBlock(in_channels + out_channels, out_channels)

    def forward(self, x: torch.Tensor, aef_skip: torch.Tensor, temporal_skip: torch.Tensor) -> torch.Tensor:
        target_size = aef_skip.shape[-2:]
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        temporal_skip = F.interpolate(
            temporal_skip,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )
        skip = self.skip_proj(torch.cat([aef_skip, temporal_skip], dim=1))
        residual = self.input_proj(x) + skip
        x = self.block(torch.cat([x, skip], dim=1))
        return x + residual


class DualBranchDeforestationModel(nn.Module):
    """AEF + Sentinel time-series segmentation model.

    Outputs:

    - ``year_logits``: ``B x 1 x H x W``
    - ``month_logits``: ``B x 12 x H x W``
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.aef_encoder = self._build_aef_encoder(config)
        self.temporal_encoder = TemporalPyramidEncoder(
            in_channels=config.temporal_channels,
            channels=config.encoder_channels,
            temporal_layers=config.temporal_layers,
            attention_heads=config.attention_heads,
        )
        if config.clay_checkpoint is not None:
            missing, unexpected = load_checkpoint_weights(
                self.temporal_encoder,
                config.clay_checkpoint,
                strict=False,
            )
            if missing or unexpected:
                warnings.warn(
                    "Loaded temporal checkpoint non-strictly "
                    f"({len(missing)} missing, {len(unexpected)} unexpected keys).",
                    RuntimeWarning,
                    stacklevel=2,
                )

        aef_channels = tuple(self.aef_encoder.out_channels)
        temporal_channels = tuple(self.temporal_encoder.out_channels)
        self.fusion = BottleneckFusion(
            aef_channels=aef_channels[-1],
            temporal_channels=temporal_channels[-1],
            fusion_channels=config.fusion_channels,
            heads=config.attention_heads,
        )

        decoder_stages = []
        in_channels = config.fusion_channels
        for level in reversed(range(len(config.encoder_channels) - 1)):
            skip_channels = aef_channels[level] + temporal_channels[level]
            out_channels = config.encoder_channels[level]
            decoder_stages.append(DecoderStage(in_channels, skip_channels, out_channels))
            in_channels = out_channels
        self.decoder = nn.ModuleList(decoder_stages)
        self.refine = ConvBlock(in_channels, in_channels)
        self.year_head = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.month_head = nn.Conv2d(in_channels, config.num_month_classes, kernel_size=1)

    @staticmethod
    def _build_aef_encoder(config: ModelConfig) -> nn.Module:
        if config.use_swin:
            try:
                return TimmSwinEncoder(
                    model_name=config.swin_name,
                    in_channels=config.aef_channels,
                    pretrained=config.pretrained_swin,
                )
            except Exception as exc:
                warnings.warn(
                    f"Falling back to convolutional AEF encoder because Swin could not be built: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return ConvPyramidEncoder(config.aef_channels, config.encoder_channels)

    def forward(self, aef: torch.Tensor, temporal: torch.Tensor) -> dict[str, torch.Tensor]:
        input_size = temporal.shape[-2:]
        aef_features = self.aef_encoder(aef)
        temporal_features = self.temporal_encoder(temporal)

        x = self.fusion(temporal_features[-1], aef_features[-1])
        for decoder_stage, level in zip(self.decoder, reversed(range(len(aef_features) - 1))):
            x = decoder_stage(x, aef_features[level], temporal_features[level])

        x = self.refine(x)
        year_logits = self.year_head(x)
        month_logits = self.month_head(x)
        if year_logits.shape[-2:] != input_size:
            year_logits = F.interpolate(year_logits, size=input_size, mode="bilinear", align_corners=False)
            month_logits = F.interpolate(month_logits, size=input_size, mode="bilinear", align_corners=False)
        return {"year_logits": year_logits, "month_logits": month_logits}
