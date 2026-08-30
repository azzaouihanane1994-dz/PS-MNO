from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.nn import functional as F


def _stat_tensors(stats: dict[str, np.ndarray], device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.as_tensor(stats["mean"], device=device, dtype=dtype).view(1, -1, 1, 1)
    std = torch.as_tensor(stats["std"], device=device, dtype=dtype).view(1, -1, 1, 1)
    return mean, std


def denormalize(x: torch.Tensor, stats: dict[str, np.ndarray]) -> torch.Tensor:
    mean, std = _stat_tensors(stats, x.device, x.dtype)
    return x * std + mean


def ddx(x: torch.Tensor, spacing: float) -> torch.Tensor:
    return (torch.roll(x, shifts=-1, dims=-2) - torch.roll(x, shifts=1, dims=-2)) / (2.0 * spacing)


def ddy(x: torch.Tensor, spacing: float) -> torch.Tensor:
    return (torch.roll(x, shifts=-1, dims=-1) - torch.roll(x, shifts=1, dims=-1)) / (2.0 * spacing)


def laplacian(x: torch.Tensor, spacing: float) -> torch.Tensor:
    return (
        torch.roll(x, shifts=-1, dims=-2)
        + torch.roll(x, shifts=1, dims=-2)
        + torch.roll(x, shifts=-1, dims=-1)
        + torch.roll(x, shifts=1, dims=-1)
        - 4.0 * x
    ) / (spacing**2)


def divergence_loss(field: torch.Tensor, channels: list[str]) -> torch.Tensor:
    if "u" not in channels or "v" not in channels:
        return field.new_tensor(0.0)
    u = field[:, channels.index("u")]
    v = field[:, channels.index("v")]
    spacing = 2.0 * torch.pi / field.shape[-1]
    div = ddx(u, float(spacing)) + ddy(v, float(spacing))
    return (div**2).mean()


def vorticity_consistency_loss(field: torch.Tensor, channels: list[str]) -> torch.Tensor:
    if not {"u", "v", "w"}.issubset(set(channels)):
        return field.new_tensor(0.0)
    u = field[:, channels.index("u")]
    v = field[:, channels.index("v")]
    w = field[:, channels.index("w")]
    spacing = 2.0 * torch.pi / field.shape[-1]
    curl = ddx(v, float(spacing)) - ddy(u, float(spacing))
    return F.mse_loss(curl, w)


def navier_stokes_residual_loss(
    pred: torch.Tensor,
    prev: torch.Tensor,
    params: torch.Tensor,
    channels: list[str],
    dt: float,
) -> torch.Tensor:
    if not {"u", "v", "w"}.issubset(set(channels)):
        return pred.new_tensor(0.0)
    iu, iv, iw = channels.index("u"), channels.index("v"), channels.index("w")
    u = prev[:, iu]
    v = prev[:, iv]
    w_prev = prev[:, iw]
    w_next = pred[:, iw]
    spacing = 2.0 * torch.pi / pred.shape[-1]
    re = (params[:, 0] * 1000.0).clamp_min(1.0).view(-1, 1, 1)
    nu = 1.0 / re
    residual = (w_next - w_prev) / dt + u * ddx(w_next, float(spacing)) + v * ddy(
        w_next, float(spacing)
    ) - nu * laplacian(w_next, float(spacing))
    return (residual**2).mean()


def spectral_magnitude_loss(pred: torch.Tensor, target: torch.Tensor, channels: list[str]) -> torch.Tensor:
    if "u" in channels and "v" in channels:
        idx = [channels.index("u"), channels.index("v")]
    else:
        idx = list(range(pred.shape[1]))
    pred_ft = torch.fft.rfft2(pred[:, idx], norm="ortho")
    true_ft = torch.fft.rfft2(target[:, idx], norm="ortho")
    return F.l1_loss(pred_ft.abs(), true_ft.abs())


def gaussian_nll(mean: torch.Tensor, target: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.exp(-logvar) * (mean - target) ** 2 + logvar).mean()


def composite_loss(
    output: dict[str, torch.Tensor],
    target_norm: torch.Tensor,
    prev_norm: torch.Tensor,
    params: torch.Tensor,
    stats: dict[str, np.ndarray],
    cfg: dict[str, Any],
    channels: list[str],
    model_name: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_cfg = cfg["train"].get("loss", {})
    dt = float(cfg["data"]["dt"])
    mean = output["mean"]
    logvar = output.get("logvar")
    mse = F.mse_loss(mean, target_norm)
    if logvar is not None and bool(loss_cfg.get("use_uncertainty_nll", True)):
        nll = gaussian_nll(mean, target_norm, logvar)
        data = mse + float(loss_cfg.get("uncertainty_nll_weight", 0.05)) * nll
    else:
        nll = mean.new_tensor(0.0)
        data = mse

    pred = denormalize(mean, stats)
    target = denormalize(target_norm, stats)
    prev = denormalize(prev_norm, stats)
    weights = {
        "data": float(loss_cfg.get("data", 1.0)),
        "navier_stokes": float(loss_cfg.get("navier_stokes", 0.0)),
        "divergence": float(loss_cfg.get("divergence", 0.0)),
        "vorticity": float(loss_cfg.get("vorticity", 0.0)),
        "spectrum": float(loss_cfg.get("spectrum", 0.0)),
        "temporal": float(loss_cfg.get("temporal", 0.0)),
    }
    if model_name == "pinn_unet":
        multiplier = float(loss_cfg.get("pinn_multiplier", 5.0))
        for key in ["navier_stokes", "divergence", "vorticity", "spectrum", "temporal"]:
            weights[key] *= multiplier

    ns = navier_stokes_residual_loss(pred, prev, params, channels, dt)
    div = divergence_loss(pred, channels)
    vort = vorticity_consistency_loss(pred, channels)
    spectrum = spectral_magnitude_loss(pred, target, channels)
    temporal = F.mse_loss(mean - prev_norm, target_norm - prev_norm)
    total = (
        weights["data"] * data
        + weights["navier_stokes"] * ns
        + weights["divergence"] * div
        + weights["vorticity"] * vort
        + weights["spectrum"] * spectrum
        + weights["temporal"] * temporal
    )
    terms = {
        "loss": float(total.detach().cpu()),
        "data": float(data.detach().cpu()),
        "mse": float(mse.detach().cpu()),
        "nll": float(nll.detach().cpu()),
        "navier_stokes": float(ns.detach().cpu()),
        "divergence": float(div.detach().cpu()),
        "vorticity": float(vort.detach().cpu()),
        "spectrum": float(spectrum.detach().cpu()),
        "temporal": float(temporal.detach().cpu()),
    }
    return total, terms
