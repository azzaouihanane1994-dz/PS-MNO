from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .layers import ConvBlock, CrossAttentionFusion, FNOBlock, PronySpectralMemory, append_grid_and_params


class PointwiseMemoryFusion(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width * 2, width, 1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, width, 1),
        )

    def forward(self, current: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return current + self.net(torch.cat([current, memory], dim=1))


class PronySpectralMNO(nn.Module):
    """Spectral neural operator with explicit learnable Prony memory kernels."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        modes: int,
        depth: int,
        dropout: float,
        memory_rank: int,
        attention_heads: int,
        attention_stride: int,
        uncertainty: bool,
        memory_kernel: str = "prony",
        use_memory: bool = True,
        use_attention: bool = True,
        use_local_refiner: bool = True,
        adaptive_memory: bool = False,
        delta_memory: bool = False,
        temporal_skip: bool = False,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.uncertainty = uncertainty
        self.temporal_skip = temporal_skip
        self.use_memory = use_memory
        self.use_attention = use_attention
        self.use_local_refiner = use_local_refiner
        frame_channels = in_channels + 2 + param_dim
        self.encoder = nn.Conv2d(frame_channels, width, 1)
        self.pre_blocks = nn.ModuleList([FNOBlock(width, modes, dropout) for _ in range(depth)])
        self.memory = (
            PronySpectralMemory(
                width,
                modes,
                memory_rank,
                history,
                kernel_type=memory_kernel,
                adaptive=adaptive_memory,
                delta_memory=delta_memory,
            )
            if use_memory
            else None
        )
        if use_memory and use_attention:
            self.fusion = CrossAttentionFusion(width, attention_heads, attention_stride)
        elif use_memory:
            self.fusion = PointwiseMemoryFusion(width, dropout)
        else:
            self.fusion = None
        self.post_blocks = nn.ModuleList([FNOBlock(width, modes, dropout) for _ in range(max(1, depth // 2))])
        self.local_refiner = ConvBlock(width, width, dropout) if use_local_refiner else None
        self.residual_scale = nn.Parameter(torch.tensor(-2.0))
        if temporal_skip:
            self.temporal_skip_scale = nn.Parameter(torch.tensor(-2.0))
        else:
            self.temporal_skip_scale = None
        self.mean_head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, out_channels, 1),
        )
        if uncertainty:
            self.logvar_head = nn.Sequential(
                nn.Conv2d(width, width, 1),
                nn.GELU(),
                nn.Conv2d(width, out_channels, 1),
            )
        else:
            self.logvar_head = None

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        frames = []
        for i in range(t):
            z = append_grid_and_params(x[:, i], params)
            z = self.encoder(z)
            for block in self.pre_blocks:
                z = block(z)
            frames.append(z)
        seq = torch.stack(frames, dim=1)
        kernels = None
        if self.memory is not None:
            memory, kernels = self.memory(seq)
            if self.fusion is None:
                fused = seq[:, -1] + memory
            else:
                fused = self.fusion(seq[:, -1], memory)
        else:
            fused = seq[:, -1]
        for block in self.post_blocks:
            fused = block(fused)
        if self.local_refiner is not None:
            fused = fused + self.local_refiner(fused)
        mean = x[:, -1, : self.out_channels] + torch.sigmoid(self.residual_scale) * self.mean_head(fused)
        if self.temporal_skip_scale is not None and t > 1:
            mean = mean + torch.sigmoid(self.temporal_skip_scale) * (
                x[:, -1, : self.out_channels] - x[:, -2, : self.out_channels]
            )
        out = {"mean": mean}
        if kernels is not None:
            out["memory_kernels"] = kernels
        if self.logvar_head is not None:
            out["logvar"] = self.logvar_head(fused).clamp(-8.0, 4.0)
        return out


def build_mno(
    in_channels: int,
    out_channels: int,
    history: int,
    param_dim: int,
    model_cfg: dict[str, Any],
) -> PronySpectralMNO:
    return PronySpectralMNO(
        in_channels=in_channels,
        out_channels=out_channels,
        history=history,
        param_dim=param_dim,
        width=int(model_cfg.get("width", 32)),
        modes=int(model_cfg.get("modes", 8)),
        depth=int(model_cfg.get("depth", 3)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        memory_rank=int(model_cfg.get("memory_rank", 4)),
        attention_heads=int(model_cfg.get("attention_heads", 4)),
        attention_stride=int(model_cfg.get("attention_stride", 1)),
        uncertainty=bool(model_cfg.get("uncertainty", True)),
        memory_kernel=str(model_cfg.get("memory_kernel", "prony")),
        use_memory=bool(model_cfg.get("use_memory", True)),
        use_attention=bool(model_cfg.get("use_attention", True)),
        use_local_refiner=bool(model_cfg.get("use_local_refiner", True)),
        adaptive_memory=bool(model_cfg.get("adaptive_memory", False)),
        delta_memory=bool(model_cfg.get("delta_memory", False)),
        temporal_skip=bool(model_cfg.get("temporal_skip", False)),
    )
