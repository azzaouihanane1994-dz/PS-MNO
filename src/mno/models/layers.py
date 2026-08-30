from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def norm_groups(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def append_grid_and_params(x: torch.Tensor, params: torch.Tensor | None) -> torch.Tensor:
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype),
        torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype),
        indexing="ij",
    )
    grid = torch.stack([xx, yy], dim=0).expand(b, -1, -1, -1)
    pieces = [x, grid]
    if params is not None:
        p = params.to(dtype=x.dtype).view(b, -1, 1, 1).expand(-1, -1, h, w)
        pieces.append(p)
    return torch.cat(pieces, dim=1)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        groups = norm_groups(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_pos = nn.Parameter(
            scale
            * torch.randn(in_channels, out_channels, modes, modes, dtype=torch.cfloat)
        )
        self.weight_neg = nn.Parameter(
            scale
            * torch.randn(in_channels, out_channels, modes, modes, dtype=torch.cfloat)
        )

    @staticmethod
    def compl_mul2d(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            b, _, h, w = x_float.shape
            x_ft = torch.fft.rfft2(x_float, norm="ortho")
            out_ft = torch.zeros(
                b,
                self.out_channels,
                h,
                w // 2 + 1,
                device=x.device,
                dtype=torch.cfloat,
            )
            m1 = min(self.modes, h // 2)
            m2 = min(self.modes, w // 2 + 1)
            out_ft[:, :, :m1, :m2] = self.compl_mul2d(
                x_ft[:, :, :m1, :m2], self.weight_pos[:, :, :m1, :m2]
            )
            out_ft[:, :, -m1:, :m2] = self.compl_mul2d(
                x_ft[:, :, -m1:, :m2], self.weight_neg[:, :, :m1, :m2]
            )
            out = torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")
        return out.to(dtype=out_dtype)


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(norm_groups(width), width)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.dropout(F.gelu(self.norm(y)))
        return x + y


class FactorizedSpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / math.sqrt(in_channels * out_channels)
        self.weight_x = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )
        self.weight_y = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            b, _, h, w = x_float.shape

            y_ft = torch.fft.rfft(x_float, dim=-1, norm="ortho")
            out_y_ft = torch.zeros(
                b,
                self.out_channels,
                h,
                w // 2 + 1,
                device=x.device,
                dtype=torch.cfloat,
            )
            my = min(self.modes, w // 2 + 1)
            out_y_ft[:, :, :, :my] = torch.einsum(
                "bihm,iom->bohm",
                y_ft[:, :, :, :my],
                self.weight_y[:, :, :my],
            )
            out_y = torch.fft.irfft(out_y_ft, n=w, dim=-1, norm="ortho")

            x_ft = torch.fft.rfft(x_float, dim=-2, norm="ortho")
            out_x_ft = torch.zeros(
                b,
                self.out_channels,
                h // 2 + 1,
                w,
                device=x.device,
                dtype=torch.cfloat,
            )
            mx = min(self.modes, h // 2 + 1)
            out_x_ft[:, :, :mx, :] = torch.einsum(
                "bimw,iom->bomw",
                x_ft[:, :, :mx, :],
                self.weight_x[:, :, :mx],
            )
            out_x = torch.fft.irfft(out_x_ft, n=h, dim=-2, norm="ortho")
        return (out_x + out_y).to(dtype=out_dtype)


class FactorizedFNOBlock(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.spectral = FactorizedSpectralConv2d(width, width, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(norm_groups(width), width)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.dropout(F.gelu(self.norm(y)))
        return x + y


class AFNOBlock(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes)
        self.pointwise = nn.Conv2d(width, width, 1)
        self.mode_gate = nn.Parameter(torch.zeros(1, width, modes, modes))
        self.shrink = nn.Parameter(torch.tensor(-4.0))
        self.norm = nn.GroupNorm(norm_groups(width), width)
        self.dropout = nn.Dropout2d(dropout)
        self.modes = modes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            b, c, h, w = x_float.shape
            x_ft = torch.fft.rfft2(x_float, norm="ortho")
            m1 = min(self.modes, h // 2)
            m2 = min(self.modes, w // 2 + 1)
            filtered = torch.zeros_like(x_ft)
            gate = torch.sigmoid(self.mode_gate[:, :, :m1, :m2].float())
            shrink = F.softplus(self.shrink.float())
            low = x_ft[:, :, :m1, :m2] * gate
            mag = low.abs()
            low = torch.where(mag > shrink, low * (mag - shrink) / (mag + 1e-6), low * 0.0)
            filtered[:, :, :m1, :m2] = low
            filtered[:, :, -m1:, :m2] = x_ft[:, :, -m1:, :m2] * gate
            y = torch.fft.irfft2(filtered, s=(h, w), norm="ortho").to(dtype=out_dtype)
        y = self.spectral(y) + self.pointwise(x)
        y = self.dropout(F.gelu(self.norm(y)))
        return x + y


class PronySpectralMemory(nn.Module):
    def __init__(
        self,
        width: int,
        modes: int,
        rank: int,
        history: int,
        kernel_type: str = "prony",
        adaptive: bool = False,
        delta_memory: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.rank = rank
        self.history = history
        self.kernel_type = kernel_type
        self.adaptive = adaptive
        self.delta_memory = delta_memory
        if kernel_type == "prony":
            self.log_decay = nn.Parameter(torch.randn(rank, width) - 1.0)
            self.amplitude = nn.Parameter(torch.randn(rank, width) * 0.05)
            self.free_kernel = None
        elif kernel_type == "free":
            self.log_decay = None
            self.amplitude = None
            self.free_kernel = nn.Parameter(torch.randn(rank, history, width) * 0.05)
        else:
            raise ValueError(f"Unsupported memory kernel type '{kernel_type}'.")
        if delta_memory:
            self.delta_scale = nn.Parameter(torch.full((rank, width), -2.0))
        else:
            self.delta_scale = None
        if adaptive:
            self.rank_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, rank),
            )
        else:
            self.rank_gate = None
        self.branch = nn.ModuleList([SpectralConv2d(width, width, modes) for _ in range(rank)])
        self.mix = nn.Sequential(
            nn.Conv2d(width * 2, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 1),
        )

    def kernels(self, steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.kernel_type == "free":
            if self.free_kernel is None:
                raise RuntimeError("Free-lag memory requested without free kernel parameters.")
            kernel = self.free_kernel[:, -steps:, :].to(device=device, dtype=dtype)
            norm = kernel.abs().sum(dim=1, keepdim=True).clamp_min(1e-4)
            return kernel / norm

        lags = torch.arange(steps - 1, -1, -1, device=device, dtype=dtype)
        if self.log_decay is None or self.amplitude is None:
            raise RuntimeError("Prony memory requested without Prony kernel parameters.")
        decay = F.softplus(self.log_decay).to(device=device, dtype=dtype) + 1e-4
        amp = self.amplitude.to(device=device, dtype=dtype)
        kernel = amp[:, None, :] * torch.exp(-decay[:, None, :] * lags[None, :, None])
        norm = kernel.abs().sum(dim=1, keepdim=True).clamp_min(1e-4)
        return kernel / norm

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = seq.shape
        kernel = self.kernels(t, seq.device, seq.dtype)
        memory = torch.einsum("btchw,rtc->brchw", seq, kernel)
        if self.delta_memory and self.delta_scale is not None:
            zero = seq[:, :1].new_zeros(b, 1, c, h, w)
            deltas = torch.cat([zero, seq[:, 1:] - seq[:, :-1]], dim=1)
            delta_memory = torch.einsum("btchw,rtc->brchw", deltas, kernel)
            scale = torch.sigmoid(self.delta_scale).to(dtype=seq.dtype).view(1, self.rank, c, 1, 1)
            memory = memory + scale * delta_memory
        if self.rank_gate is not None:
            gate = torch.sigmoid(self.rank_gate(seq[:, -1])).to(dtype=seq.dtype)
            memory = memory * gate.view(b, self.rank, 1, 1, 1)
        branches = [self.branch[r](memory[:, r]) for r in range(self.rank)]
        mem = torch.stack(branches, dim=0).sum(dim=0) / math.sqrt(self.rank)
        fused = self.mix(torch.cat([seq[:, -1], mem], dim=1))
        return fused, kernel.detach()


class CrossAttentionFusion(nn.Module):
    def __init__(self, width: int, heads: int, stride: int = 1) -> None:
        super().__init__()
        self.stride = max(1, stride)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm_q = nn.LayerNorm(width)
        self.norm_m = nn.LayerNorm(width)
        self.gate = nn.Sequential(nn.Conv2d(width * 3, width, 1), nn.Sigmoid())
        self.proj = nn.Conv2d(width, width, 1)

    def forward(self, current: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        _, _, h, w = current.shape
        q_map = current
        m_map = memory
        if self.stride > 1:
            q_map = F.avg_pool2d(q_map, self.stride)
            m_map = F.avg_pool2d(m_map, self.stride)
        q = q_map.flatten(2).transpose(1, 2)
        m = m_map.flatten(2).transpose(1, 2)
        out, _ = self.attn(self.norm_q(q), self.norm_m(m), self.norm_m(m), need_weights=False)
        out = out.transpose(1, 2).reshape_as(q_map)
        if self.stride > 1:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        out = self.proj(out)
        gate = self.gate(torch.cat([current, memory, out], dim=1))
        return current + gate * out + (1.0 - gate) * memory
