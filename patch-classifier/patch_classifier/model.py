"""Multimodal patch classifiers."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, Swin_T_Weights, resnet18, swin_t
from torchvision.models.swin_transformer import SwinTransformer

from .config import ModelConfig


class ResNet18PatchEncoder(nn.Module):
    """ResNet18 encoder with a replaced first convolution for arbitrary channels."""

    def __init__(
        self,
        in_channels: int,
        feature_dim: int,
        dropout: float = 0.0,
        pretrained: bool = True,
        reuse_rgb_stem: bool = False,
        rgb_indices: tuple[int, int, int] = (0, 1, 2),
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        pretrained_conv1 = backbone.conv1
        if in_channels != 3 or reuse_rgb_stem:
            backbone.conv1 = self._make_input_conv(
                in_channels=in_channels,
                pretrained_conv1=pretrained_conv1,
                reuse_rgb_stem=reuse_rgb_stem and pretrained,
                rgb_indices=rgb_indices,
            )
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.projection = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.projection(features)

    @staticmethod
    def _make_input_conv(
        in_channels: int,
        pretrained_conv1: nn.Conv2d,
        reuse_rgb_stem: bool,
        rgb_indices: tuple[int, int, int],
    ) -> nn.Conv2d:
        conv = nn.Conv2d(
            in_channels,
            pretrained_conv1.out_channels,
            kernel_size=pretrained_conv1.kernel_size,
            stride=pretrained_conv1.stride,
            padding=pretrained_conv1.padding,
            bias=False,
        )
        if reuse_rgb_stem:
            if len(rgb_indices) != 3 or any(idx < 0 or idx >= in_channels for idx in rgb_indices):
                raise ValueError(f"Invalid RGB channel indices for {in_channels} input channels: {rgb_indices}")
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
            with torch.no_grad():
                # Pretrained ResNet expects RGB order. Sentinel-2 input order is
                # B1, B2, B3, B4, ...; default indices map R/G/B to B4/B3/B2.
                conv.weight[:, rgb_indices[0]] = pretrained_conv1.weight[:, 0]
                conv.weight[:, rgb_indices[1]] = pretrained_conv1.weight[:, 1]
                conv.weight[:, rgb_indices[2]] = pretrained_conv1.weight[:, 2]
        else:
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        return conv


class SwinPatchEncoder(nn.Module):
    """Lightweight Swin encoder with partial initialization from torchvision Swin-T."""

    _PRETRAINED_STATE_CACHE: dict[str, torch.Tensor] | None = None

    def __init__(
        self,
        in_channels: int,
        feature_dim: int,
        pad_size: int = 32,
        patch_size: int = 2,
        embed_dim: int = 64,
        depths: tuple[int, ...] = (2, 2, 2, 2),
        num_heads: tuple[int, ...] = (2, 4, 8, 16),
        window_size: int = 4,
        stochastic_depth_prob: float = 0.1,
        dropout: float = 0.0,
        pretrained: bool = True,
        reuse_rgb_stem: bool = False,
        rgb_indices: tuple[int, int, int] = (0, 1, 2),
    ) -> None:
        super().__init__()
        backbone = SwinTransformer(
            patch_size=[patch_size, patch_size],
            embed_dim=embed_dim,
            depths=list(depths),
            num_heads=list(num_heads),
            window_size=[window_size, window_size],
            dropout=dropout,
            stochastic_depth_prob=stochastic_depth_prob,
        )
        if pretrained:
            pretrained_patch = self._load_pretrained_backbone(backbone)
        else:
            pretrained_patch = backbone.features[0][0]
        if in_channels != 3 or reuse_rgb_stem:
            backbone.features[0][0] = self._make_input_patch_embedding(
                in_channels=in_channels,
                pretrained_patch=pretrained_patch,
                reuse_rgb_stem=reuse_rgb_stem and pretrained,
                rgb_indices=rgb_indices,
            )
        backbone_input_dim = int(backbone.head.in_features)
        backbone.head = nn.Identity()
        self.backbone = backbone
        self.pad_size = int(pad_size)
        self.projection = nn.Sequential(
            nn.Linear(backbone_input_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._pad_to_square(x, self.pad_size)
        features = self.backbone(x)
        return self.projection(features)

    @staticmethod
    def _pad_to_square(x: torch.Tensor, size: int) -> torch.Tensor:
        height, width = x.shape[-2:]
        if height > size or width > size:
            raise ValueError(f"Input patch size {(height, width)} exceeds configured Swin pad size {size}.")
        pad_h = size - height
        pad_w = size - width
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h))

    @classmethod
    def _get_pretrained_state(cls) -> dict[str, torch.Tensor]:
        if cls._PRETRAINED_STATE_CACHE is None:
            cls._PRETRAINED_STATE_CACHE = swin_t(weights=Swin_T_Weights.DEFAULT).state_dict()
        return cls._PRETRAINED_STATE_CACHE

    @classmethod
    def _load_pretrained_backbone(cls, backbone: SwinTransformer) -> nn.Conv2d:
        source_state = cls._get_pretrained_state()
        target_state = backbone.state_dict()
        adapted_state: dict[str, torch.Tensor] = {}
        for key, target in target_state.items():
            source = source_state.get(key)
            if source is None:
                continue
            adapted = cls._adapt_pretrained_tensor(key, source, target)
            if adapted is not None:
                adapted_state[key] = adapted
        backbone.load_state_dict(adapted_state, strict=False)
        return backbone.features[0][0]

    @classmethod
    def _adapt_pretrained_tensor(
        cls,
        key: str,
        source: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor | None:
        if key.endswith("relative_position_index"):
            return None
        if source.shape == target.shape:
            return source
        if key.endswith("relative_position_bias_table"):
            return cls._resize_relative_position_bias(source, target)
        if source.ndim != target.ndim:
            return None
        if source.ndim == 1:
            return source[: target.shape[0]]
        if source.ndim == 2:
            return source[: target.shape[0], : target.shape[1]]
        if source.ndim == 4:
            if key == "features.0.0.weight":
                return cls._resize_patch_embedding(source, target)
            return source[: target.shape[0], : target.shape[1], : target.shape[2], : target.shape[3]]
        return None

    @staticmethod
    def _resize_patch_embedding(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        resized = F.interpolate(
            source.permute(1, 0, 2, 3),
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).permute(1, 0, 2, 3)
        return resized[: target.shape[0], : target.shape[1]]

    @staticmethod
    def _resize_relative_position_bias(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        src_len, src_heads = source.shape
        tgt_len, tgt_heads = target.shape
        src_size = int(math.isqrt(src_len))
        tgt_size = int(math.isqrt(tgt_len))
        if src_size * src_size != src_len or tgt_size * tgt_size != tgt_len:
            return source[:tgt_len, :tgt_heads]
        table = source.transpose(0, 1).reshape(1, src_heads, src_size, src_size)
        table = F.interpolate(table, size=(tgt_size, tgt_size), mode="bicubic", align_corners=False)
        table = table.reshape(src_heads, tgt_len).transpose(0, 1)
        return table[:, :tgt_heads]

    @staticmethod
    def _make_input_patch_embedding(
        in_channels: int,
        pretrained_patch: nn.Conv2d,
        reuse_rgb_stem: bool,
        rgb_indices: tuple[int, int, int],
    ) -> nn.Conv2d:
        patch = nn.Conv2d(
            in_channels,
            pretrained_patch.out_channels,
            kernel_size=pretrained_patch.kernel_size,
            stride=pretrained_patch.stride,
            padding=pretrained_patch.padding,
            bias=pretrained_patch.bias is not None,
        )
        nn.init.kaiming_normal_(patch.weight, mode="fan_out", nonlinearity="relu")
        if patch.bias is not None:
            nn.init.zeros_(patch.bias)

        if reuse_rgb_stem:
            if len(rgb_indices) != 3 or any(idx < 0 or idx >= in_channels for idx in rgb_indices):
                raise ValueError(f"Invalid RGB channel indices for {in_channels} input channels: {rgb_indices}")
            with torch.no_grad():
                # Pretrained Swin expects RGB order. Sentinel-2 input order is
                # B1, B2, B3, B4, ...; default indices map R/G/B to B4/B3/B2.
                patch.weight[:, rgb_indices[0]] = pretrained_patch.weight[:, 0]
                patch.weight[:, rgb_indices[1]] = pretrained_patch.weight[:, 1]
                patch.weight[:, rgb_indices[2]] = pretrained_patch.weight[:, 2]
                if patch.bias is not None and pretrained_patch.bias is not None:
                    patch.bias.copy_(pretrained_patch.bias)
        return patch


class TemporalLSTMBranch(nn.Module):
    """Apply one shared spatial encoder over monthly patches, then aggregate with BiLSTM."""

    def __init__(
        self,
        spatial_encoder: nn.Module,
        feature_dim: int,
        lstm_hidden: int,
        lstm_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = spatial_encoder
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.out_dim = lstm_hidden * 2

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = x.shape
        encoded = self.encoder(x.reshape(batch * time, channels, height, width))
        encoded = encoded.reshape(batch, time, -1)

        mask = mask.to(dtype=encoded.dtype).clamp(0.0, 1.0)
        encoded = encoded * mask.unsqueeze(-1)
        sequence, _ = self.lstm(encoded)

        weights = mask.unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled = (sequence * weights).sum(dim=1) / denom
        has_data = (mask.sum(dim=1, keepdim=True) > 0).to(dtype=pooled.dtype)
        return pooled * has_data


class TemporalResNetBranch(TemporalLSTMBranch):
    """Apply one shared ResNet18 over monthly patches, then aggregate with BiLSTM."""

    def __init__(
        self,
        in_channels: int,
        feature_dim: int,
        lstm_hidden: int,
        lstm_layers: int,
        dropout: float,
        pretrained: bool,
        reuse_rgb_stem: bool = False,
        rgb_indices: tuple[int, int, int] = (0, 1, 2),
    ) -> None:
        super().__init__(
            ResNet18PatchEncoder(
                in_channels,
                feature_dim,
                dropout=dropout,
                pretrained=pretrained,
                reuse_rgb_stem=reuse_rgb_stem,
                rgb_indices=rgb_indices,
            ),
            feature_dim=feature_dim,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout,
        )


class TemporalTransformerBranch(nn.Module):
    """Apply one shared spatial encoder over months, then aggregate with a CLS token."""

    def __init__(
        self,
        spatial_encoder: nn.Module,
        feature_dim: int,
        transformer_layers: int,
        transformer_heads: int,
        transformer_ff_dim: int,
        dropout: float,
        max_time: int = 12,
    ) -> None:
        super().__init__()
        if feature_dim % transformer_heads != 0:
            raise ValueError(f"feature_dim={feature_dim} must be divisible by transformer_heads={transformer_heads}")
        self.encoder = spatial_encoder
        self.cls_token = nn.Parameter(torch.zeros(1, 1, feature_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_time + 1, feature_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.norm = nn.LayerNorm(feature_dim)
        self.out_dim = feature_dim
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: B x T x C x H x W. The spatial encoder is shared across all months.
        batch, time, channels, height, width = x.shape
        if time + 1 > self.pos_embed.shape[1]:
            raise ValueError(f"Temporal sequence length {time} exceeds configured maximum {self.pos_embed.shape[1] - 1}")

        encoded = self.encoder(x.reshape(batch * time, channels, height, width))
        encoded = encoded.reshape(batch, time, -1)

        mask = mask.to(dtype=encoded.dtype).clamp(0.0, 1.0)
        encoded = encoded * mask.unsqueeze(-1)
        cls = self.cls_token.expand(batch, -1, -1)
        sequence = torch.cat([cls, encoded], dim=1) + self.pos_embed[:, : time + 1]
        cls_padding = torch.zeros(batch, 1, dtype=torch.bool, device=sequence.device)
        month_padding = mask < 0.5
        padding_mask = torch.cat([cls_padding, month_padding], dim=1)

        output = self.transformer(sequence, src_key_padding_mask=padding_mask)
        pooled = self.norm(output[:, 0])
        has_data = (mask.sum(dim=1, keepdim=True) > 0).to(dtype=pooled.dtype)
        return pooled * has_data


class MultimodalPatchClassifier(nn.Module):
    """S1 temporal branch, S2 temporal branch, AEF static branch, and MLP head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.architecture = config.architecture
        s2_rgb_indices = tuple(int(idx) for idx in config.s2_rgb_indices)
        architecture = config.architecture.lower().replace("+", "_").replace("-", "_")
        if architecture in {"resnet18_bilstm", "resnet18_bi_lstm"}:
            self.s1_branch = TemporalResNetBranch(
                in_channels=config.s1_channels,
                feature_dim=config.feature_dim,
                lstm_hidden=config.lstm_hidden,
                lstm_layers=config.lstm_layers,
                dropout=config.dropout,
                pretrained=config.resnet_pretrained,
            )
            self.s2_branch = TemporalResNetBranch(
                in_channels=config.s2_channels,
                feature_dim=config.feature_dim,
                lstm_hidden=config.lstm_hidden,
                lstm_layers=config.lstm_layers,
                dropout=config.dropout,
                pretrained=config.resnet_pretrained,
                reuse_rgb_stem=True,
                rgb_indices=s2_rgb_indices,
            )
            self.aef_branch = ResNet18PatchEncoder(
                in_channels=config.aef_channels,
                feature_dim=config.feature_dim,
                dropout=config.dropout,
                pretrained=config.resnet_pretrained,
                reuse_rgb_stem=False,
            )
        elif architecture in {
            "swin_light_transformer",
            "swin_transformer",
            "swin_t_transformer",
            "swin_t_temporal_transformer",
        }:
            self.s1_branch = TemporalTransformerBranch(
                SwinPatchEncoder(
                    in_channels=config.s1_channels,
                    feature_dim=config.feature_dim,
                    pad_size=config.swin_pad_size,
                    patch_size=config.swin_patch_size,
                    embed_dim=config.swin_embed_dim,
                    depths=tuple(int(v) for v in config.swin_depths),
                    num_heads=tuple(int(v) for v in config.swin_num_heads),
                    window_size=config.swin_window_size,
                    stochastic_depth_prob=config.swin_stochastic_depth_prob,
                    dropout=config.dropout,
                    pretrained=config.swin_pretrained,
                ),
                feature_dim=config.feature_dim,
                transformer_layers=config.transformer_layers,
                transformer_heads=config.transformer_heads,
                transformer_ff_dim=config.transformer_ff_dim,
                dropout=config.dropout,
            )
            self.s2_branch = TemporalTransformerBranch(
                SwinPatchEncoder(
                    in_channels=config.s2_channels,
                    feature_dim=config.feature_dim,
                    pad_size=config.swin_pad_size,
                    patch_size=config.swin_patch_size,
                    embed_dim=config.swin_embed_dim,
                    depths=tuple(int(v) for v in config.swin_depths),
                    num_heads=tuple(int(v) for v in config.swin_num_heads),
                    window_size=config.swin_window_size,
                    stochastic_depth_prob=config.swin_stochastic_depth_prob,
                    dropout=config.dropout,
                    pretrained=config.swin_pretrained,
                    reuse_rgb_stem=True,
                    rgb_indices=s2_rgb_indices,
                ),
                feature_dim=config.feature_dim,
                transformer_layers=config.transformer_layers,
                transformer_heads=config.transformer_heads,
                transformer_ff_dim=config.transformer_ff_dim,
                dropout=config.dropout,
            )
            self.aef_branch = SwinPatchEncoder(
                in_channels=config.aef_channels,
                feature_dim=config.feature_dim,
                pad_size=config.swin_pad_size,
                patch_size=config.swin_patch_size,
                embed_dim=config.swin_embed_dim,
                depths=tuple(int(v) for v in config.swin_depths),
                num_heads=tuple(int(v) for v in config.swin_num_heads),
                window_size=config.swin_window_size,
                stochastic_depth_prob=config.swin_stochastic_depth_prob,
                dropout=config.dropout,
                pretrained=config.swin_pretrained,
            )
        elif architecture in {"swin_light_bilstm", "swin_bilstm"}:
            self.s1_branch = TemporalLSTMBranch(
                SwinPatchEncoder(
                    in_channels=config.s1_channels,
                    feature_dim=config.feature_dim,
                    pad_size=config.swin_pad_size,
                    patch_size=config.swin_patch_size,
                    embed_dim=config.swin_embed_dim,
                    depths=tuple(int(v) for v in config.swin_depths),
                    num_heads=tuple(int(v) for v in config.swin_num_heads),
                    window_size=config.swin_window_size,
                    stochastic_depth_prob=config.swin_stochastic_depth_prob,
                    dropout=config.dropout,
                    pretrained=config.swin_pretrained,
                ),
                feature_dim=config.feature_dim,
                lstm_hidden=config.lstm_hidden,
                lstm_layers=config.lstm_layers,
                dropout=config.dropout,
            )
            self.s2_branch = TemporalLSTMBranch(
                SwinPatchEncoder(
                    in_channels=config.s2_channels,
                    feature_dim=config.feature_dim,
                    pad_size=config.swin_pad_size,
                    patch_size=config.swin_patch_size,
                    embed_dim=config.swin_embed_dim,
                    depths=tuple(int(v) for v in config.swin_depths),
                    num_heads=tuple(int(v) for v in config.swin_num_heads),
                    window_size=config.swin_window_size,
                    stochastic_depth_prob=config.swin_stochastic_depth_prob,
                    dropout=config.dropout,
                    pretrained=config.swin_pretrained,
                    reuse_rgb_stem=True,
                    rgb_indices=s2_rgb_indices,
                ),
                feature_dim=config.feature_dim,
                lstm_hidden=config.lstm_hidden,
                lstm_layers=config.lstm_layers,
                dropout=config.dropout,
            )
            self.aef_branch = SwinPatchEncoder(
                in_channels=config.aef_channels,
                feature_dim=config.feature_dim,
                pad_size=config.swin_pad_size,
                patch_size=config.swin_patch_size,
                embed_dim=config.swin_embed_dim,
                depths=tuple(int(v) for v in config.swin_depths),
                num_heads=tuple(int(v) for v in config.swin_num_heads),
                window_size=config.swin_window_size,
                stochastic_depth_prob=config.swin_stochastic_depth_prob,
                dropout=config.dropout,
                pretrained=config.swin_pretrained,
            )
        else:
            raise ValueError(f"Unknown model architecture: {config.architecture}")

        fusion_dim = self.s1_branch.out_dim + self.s2_branch.out_dim + config.feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU() if architecture.startswith("swin") else nn.ReLU(inplace=True),
            nn.Dropout(config.dropout),
            nn.Linear(fusion_dim // 2, 1),
        )

    def forward(
        self,
        s1: torch.Tensor,
        s2: torch.Tensor,
        aef: torch.Tensor,
        s1_mask: torch.Tensor,
        s2_mask: torch.Tensor,
    ) -> torch.Tensor:
        s1_feat = self.s1_branch(s1, s1_mask)
        s2_feat = self.s2_branch(s2, s2_mask)
        aef_feat = self.aef_branch(aef)
        fused = torch.cat([s1_feat, s2_feat, aef_feat], dim=1)
        return self.classifier(fused).squeeze(1)
