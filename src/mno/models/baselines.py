from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .layers import (
    AFNOBlock,
    ConvBlock,
    FactorizedFNOBlock,
    FNOBlock,
    append_grid_and_params,
    norm_groups,
)


class PersistenceModel(nn.Module):
    trainable = False

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return {"mean": x[:, -1, : self.out_channels]}


class FNOOperator(nn.Module):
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
        adaptive: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.history = history
        input_channels = history * in_channels + 2 + param_dim
        self.lift = nn.Conv2d(input_channels, width, 1)
        block_cls = AFNOBlock if adaptive else FNOBlock
        self.blocks = nn.Sequential(*[block_cls(width, modes, dropout) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = x.reshape(b, t * c, h, w)
        z = append_grid_and_params(z, params)
        z = self.blocks(self.lift(z))
        return {"mean": x[:, -1, : self.out_channels] + self.head(z)}


class FFNOOperator(nn.Module):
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
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        input_channels = history * in_channels + 2 + param_dim
        self.lift = nn.Conv2d(input_channels, width, 1)
        self.blocks = nn.Sequential(
            *[FactorizedFNOBlock(width, modes, dropout) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = x.reshape(b, t * c, h, w)
        z = append_grid_and_params(z, params)
        z = self.blocks(self.lift(z))
        return {"mean": x[:, -1, : self.out_channels] + self.head(z)}


class UNetOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        input_channels = history * in_channels + 2 + param_dim
        self.enc1 = ConvBlock(input_channels, width, dropout)
        self.enc2 = ConvBlock(width, width * 2, dropout)
        self.enc3 = ConvBlock(width * 2, width * 4, dropout)
        self.mid = ConvBlock(width * 4, width * 4, dropout)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 2, stride=2)
        self.dec2 = ConvBlock(width * 4, width * 2, dropout)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 2, stride=2)
        self.dec1 = ConvBlock(width * 2, width, dropout)
        self.head = nn.Conv2d(width, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = append_grid_and_params(x.reshape(b, t * c, h, w), params)
        e1 = self.enc1(z)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        mid = self.mid(e3)
        d2 = self.up2(mid)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return {"mean": x[:, -1, : self.out_channels] + self.head(d1)}


class DeepONetOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.width = width
        pooled = history * in_channels * 8 * 8 + param_dim
        self.branch = nn.Sequential(
            nn.Linear(pooled, width * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, out_channels * width),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        pooled = F.adaptive_avg_pool2d(x.reshape(b, t * c, h, w), (8, 8)).flatten(1)
        if params is not None:
            pooled = torch.cat([pooled, params.to(dtype=x.dtype)], dim=1)
        branch = self.branch(pooled).view(b, self.out_channels, self.width)
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype),
            torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=-1).reshape(h * w, 2)
        trunk = self.trunk(coords)
        out = torch.einsum("bow,nw->bon", branch, trunk).view(b, self.out_channels, h, w)
        out = out / math.sqrt(self.width) + self.bias.view(1, -1, 1, 1)
        return {"mean": x[:, -1, : self.out_channels] + out}


class TransformerOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        depth: int,
        dropout: float,
        patch_size: int,
        heads: int,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        input_channels = history * in_channels + 2 + param_dim
        self.embed = nn.Conv2d(input_channels, width, patch_size, stride=patch_size)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.decode = nn.Sequential(
            nn.ConvTranspose2d(width, width, patch_size, stride=patch_size),
            nn.GELU(),
            nn.Conv2d(width, out_channels, 1),
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = append_grid_and_params(x.reshape(b, t * c, h, w), params)
        z = self.embed(z)
        hp, wp = z.shape[-2:]
        tokens = z.flatten(2).transpose(1, 2)
        tokens = self.encoder(tokens)
        z = tokens.transpose(1, 2).reshape(b, -1, hp, wp)
        out = self.decode(z)
        if out.shape[-2:] != (h, w):
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return {"mean": x[:, -1, : self.out_channels] + out}


class GraphKernelBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.wide = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.mix = nn.Conv2d(width * 3, width, 1)
        self.norm = nn.GroupNorm(norm_groups(width), width)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = F.avg_pool2d(x, 3, stride=1, padding=1)
        msg = torch.cat([self.local(x), self.wide(x), pooled], dim=1)
        msg = self.dropout(F.gelu(self.norm(self.mix(msg))))
        return x + msg


class GNOOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        input_channels = history * in_channels + 2 + param_dim
        self.lift = nn.Conv2d(input_channels, width, 1)
        self.blocks = nn.Sequential(*[GraphKernelBlock(width, dropout) for _ in range(depth)])
        self.head = nn.Conv2d(width, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = append_grid_and_params(x.reshape(b, t * c, h, w), params)
        z = self.blocks(self.lift(z))
        return {"mean": x[:, -1, : self.out_channels] + self.head(z)}


class NeuralODEOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        depth: int,
        dropout: float,
        ode_steps: int,
    ) -> None:
        super().__init__()
        input_channels = history * in_channels + 2 + param_dim
        self.lift = nn.Conv2d(input_channels, width, 1)
        self.field = nn.Sequential(
            *[
                layer
                for _ in range(depth)
                for layer in (
                    nn.Conv2d(width, width, 3, padding=1),
                    nn.GroupNorm(norm_groups(width), width),
                    nn.GELU(),
                    nn.Dropout2d(dropout),
                )
            ]
        )
        self.head = nn.Conv2d(width, out_channels, 1)
        self.ode_steps = ode_steps
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, c, h, w = x.shape
        z = append_grid_and_params(x.reshape(b, t * c, h, w), params)
        state = self.lift(z)
        dt = 1.0 / max(1, self.ode_steps)
        for _ in range(self.ode_steps):
            state = state + dt * self.field(state)
        return {"mean": x[:, -1, : self.out_channels] + self.head(state)}


class StateSpaceOperator(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        history: int,
        param_dim: int,
        width: int,
        depth: int,
        dropout: float,
    ) -> None:
        super().__init__()
        frame_channels = in_channels + 2 + param_dim
        self.encoder = nn.Conv2d(frame_channels, width, 1)
        self.decay = nn.Parameter(torch.zeros(width))
        self.input_gate = nn.Conv2d(width * 2, width, 1)
        self.blocks = nn.Sequential(*[GraphKernelBlock(width, dropout) for _ in range(depth)])
        self.head = nn.Conv2d(width, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, params: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        b, t, _, h, w = x.shape
        state = torch.zeros(b, self.decay.numel(), h, w, device=x.device, dtype=x.dtype)
        alpha = torch.sigmoid(self.decay).view(1, -1, 1, 1)
        for i in range(t):
            frame = append_grid_and_params(x[:, i], params)
            z = self.encoder(frame)
            gate = torch.sigmoid(self.input_gate(torch.cat([state, z], dim=1)))
            state = alpha * state + gate * z
        state = self.blocks(state)
        return {"mean": x[:, -1, : self.out_channels] + self.head(state)}


def build_baseline(
    name: str,
    in_channels: int,
    out_channels: int,
    history: int,
    param_dim: int,
    model_cfg: dict[str, Any],
) -> nn.Module:
    width = int(model_cfg.get("width", 32))
    modes = int(model_cfg.get("modes", 8))
    depth = int(model_cfg.get("depth", 3))
    dropout = float(model_cfg.get("dropout", 0.0))
    if name == "persistence":
        return PersistenceModel(out_channels)
    if name == "fno":
        return FNOOperator(in_channels, out_channels, history, param_dim, width, modes, depth, dropout)
    if name == "ffno":
        return FFNOOperator(in_channels, out_channels, history, param_dim, width, modes, depth, dropout)
    if name == "afno":
        return FNOOperator(
            in_channels,
            out_channels,
            history,
            param_dim,
            width,
            modes,
            depth,
            dropout,
            adaptive=True,
        )
    if name in {"unet", "uno", "pinn_unet"}:
        return UNetOperator(in_channels, out_channels, history, param_dim, width, dropout)
    if name == "deeponet":
        return DeepONetOperator(in_channels, out_channels, history, param_dim, width, dropout)
    if name == "transformer":
        return TransformerOperator(
            in_channels,
            out_channels,
            history,
            param_dim,
            width,
            max(1, depth),
            dropout,
            int(model_cfg.get("patch_size", 4)),
            int(model_cfg.get("attention_heads", 4)),
        )
    if name == "gno":
        return GNOOperator(in_channels, out_channels, history, param_dim, width, depth, dropout)
    if name == "neuralode":
        return NeuralODEOperator(
            in_channels,
            out_channels,
            history,
            param_dim,
            width,
            depth,
            dropout,
            int(model_cfg.get("ode_steps", 4)),
        )
    if name in {"ssm", "state_space"}:
        return StateSpaceOperator(in_channels, out_channels, history, param_dim, width, depth, dropout)
    raise KeyError(name)
