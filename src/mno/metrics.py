from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity


def _channel_idx(channels: list[str], name: str) -> int | None:
    return channels.index(name) if name in channels else None


def _ddx_np(x: np.ndarray) -> np.ndarray:
    dx = 2.0 * np.pi / x.shape[-2]
    return (np.roll(x, -1, axis=-2) - np.roll(x, 1, axis=-2)) / (2.0 * dx)


def _ddy_np(x: np.ndarray) -> np.ndarray:
    dx = 2.0 * np.pi / x.shape[-1]
    return (np.roll(x, -1, axis=-1) - np.roll(x, 1, axis=-1)) / (2.0 * dx)


def divergence(field: np.ndarray, channels: list[str]) -> np.ndarray:
    iu = _channel_idx(channels, "u")
    iv = _channel_idx(channels, "v")
    if iu is None or iv is None:
        return np.zeros(field.shape[:-3] + field.shape[-2:], dtype=np.float32)
    return _ddx_np(field[..., iu, :, :]) + _ddy_np(field[..., iv, :, :])


def curl_from_velocity(field: np.ndarray, channels: list[str]) -> np.ndarray:
    iu = _channel_idx(channels, "u")
    iv = _channel_idx(channels, "v")
    if iu is None or iv is None:
        return np.zeros(field.shape[:-3] + field.shape[-2:], dtype=np.float32)
    return _ddx_np(field[..., iv, :, :]) - _ddy_np(field[..., iu, :, :])


def radial_energy_spectrum(field: np.ndarray, channels: list[str], bins: int | None = None) -> np.ndarray:
    iu = _channel_idx(channels, "u")
    iv = _channel_idx(channels, "v")
    if iu is None or iv is None:
        data = field[..., 0, :, :]
        energy_density = np.abs(np.fft.rfft2(data, norm="ortho")) ** 2
    else:
        u = field[..., iu, :, :]
        v = field[..., iv, :, :]
        energy_density = 0.5 * (
            np.abs(np.fft.rfft2(u, norm="ortho")) ** 2
            + np.abs(np.fft.rfft2(v, norm="ortho")) ** 2
        )
    h, rw = energy_density.shape[-2:]
    kx = np.fft.fftfreq(h) * h
    ky = np.fft.rfftfreq((rw - 1) * 2) * ((rw - 1) * 2)
    kkx, kky = np.meshgrid(kx, ky, indexing="ij")
    kr = np.sqrt(kkx**2 + kky**2).astype(np.int32)
    max_bin = int(kr.max()) + 1 if bins is None else bins
    spec = np.zeros(energy_density.shape[:-2] + (max_bin,), dtype=np.float64)
    for b in range(max_bin):
        mask = kr == b
        if mask.any():
            spec[..., b] = energy_density[..., mask].mean(axis=-1)
    return spec


def ssim_score(pred: np.ndarray, true: np.ndarray) -> float:
    values: list[float] = []
    for c in range(pred.shape[0]):
        p = pred[c]
        t = true[c]
        data_range = float(t.max() - t.min())
        if data_range < 1e-8:
            values.append(1.0 if np.allclose(p, t) else 0.0)
        else:
            values.append(float(structural_similarity(t, p, data_range=data_range)))
    return float(np.mean(values))


def rollout_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    channels: list[str],
    model_name: str,
    trajectory: int,
    reynolds: float | None = None,
) -> pd.DataFrame:
    rows = []
    vort_idx = _channel_idx(channels, "w")
    pred_div = divergence(pred, channels)
    true_div = divergence(true, channels)
    pred_spec = radial_energy_spectrum(pred, channels)
    true_spec = radial_energy_spectrum(true, channels, bins=pred_spec.shape[-1])
    eps = 1e-8
    for step in range(pred.shape[0]):
        err = pred[step] - true[step]
        rel_l2 = np.linalg.norm(err.reshape(-1)) / (np.linalg.norm(true[step].reshape(-1)) + eps)
        if vort_idx is not None:
            vort_rmse = float(np.sqrt(np.mean((pred[step, vort_idx] - true[step, vort_idx]) ** 2)))
        else:
            pred_curl = curl_from_velocity(pred[step : step + 1], channels)[0]
            true_curl = curl_from_velocity(true[step : step + 1], channels)[0]
            vort_rmse = float(np.sqrt(np.mean((pred_curl - true_curl) ** 2)))
        spec_err = np.mean(np.abs(pred_spec[step] - true_spec[step])) / (
            np.mean(np.abs(true_spec[step])) + eps
        )
        energy_true = float(np.mean(true[step] ** 2))
        energy_pred = float(np.mean(pred[step] ** 2))
        rows.append(
            {
                "model": model_name,
                "trajectory": trajectory,
                "reynolds": float(reynolds) if reynolds is not None else np.nan,
                "step": step + 1,
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mae": float(np.mean(np.abs(err))),
                "relative_l2": float(rel_l2),
                "ssim": ssim_score(pred[step], true[step]),
                "vorticity_rmse": vort_rmse,
                "divergence_rmse": float(np.sqrt(np.mean((pred_div[step] - true_div[step]) ** 2))),
                "energy_spectrum_error": float(spec_err),
                "energy_ratio": energy_pred / (energy_true + eps),
                "stable": bool(np.isfinite(pred[step]).all() and energy_pred < 100.0 * (energy_true + eps)),
            }
        )
    return pd.DataFrame(rows)


def summarize_rollout(df: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        "rmse",
        "mae",
        "relative_l2",
        "ssim",
        "vorticity_rmse",
        "divergence_rmse",
        "energy_spectrum_error",
        "energy_ratio",
    ]
    summary = df.groupby("model")[numeric].mean().reset_index()
    stability = df.groupby("model")["stable"].mean().rename("rollout_stability").reset_index()
    return summary.merge(stability, on="model")


def summarize_rollout_by_reynolds(df: pd.DataFrame) -> pd.DataFrame:
    if "reynolds" not in df.columns:
        return pd.DataFrame()
    numeric = [
        "rmse",
        "mae",
        "relative_l2",
        "ssim",
        "vorticity_rmse",
        "divergence_rmse",
        "energy_spectrum_error",
        "energy_ratio",
    ]
    valid = df.dropna(subset=["reynolds"])
    if valid.empty:
        return pd.DataFrame()
    summary = valid.groupby(["model", "reynolds"])[numeric].mean().reset_index()
    stability = (
        valid.groupby(["model", "reynolds"])["stable"]
        .mean()
        .rename("rollout_stability")
        .reset_index()
    )
    return summary.merge(stability, on=["model", "reynolds"])


def calibration_metrics(
    pred: np.ndarray,
    true: np.ndarray,
    uncertainty_std: np.ndarray,
    model_name: str,
) -> dict[str, float | str]:
    err = pred.astype(np.float64) - true.astype(np.float64)
    sigma = uncertainty_std.astype(np.float64)
    abs_err = np.abs(err).reshape(-1)
    sigma_flat = sigma.reshape(-1)
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    has_uncertainty = bool(np.any(sigma_flat > 1e-12))
    row: dict[str, float | str] = {
        "model": model_name,
        "global_rmse": rmse,
        "global_mae": mae,
        "mean_uncertainty_std": float(np.mean(sigma_flat)) if has_uncertainty else np.nan,
        "median_uncertainty_std": float(np.median(sigma_flat)) if has_uncertainty else np.nan,
        "gaussian_nll": np.nan,
        "standardized_rmse": np.nan,
        "coverage_1sigma": np.nan,
        "coverage_2sigma": np.nan,
        "coverage_3sigma": np.nan,
        "uncertainty_error_corr": np.nan,
        "calibration_ece": np.nan,
    }
    if not has_uncertainty:
        return row

    eps = 1e-8
    var = sigma_flat**2 + eps
    err_flat = err.reshape(-1)
    row["gaussian_nll"] = float(0.5 * np.mean(err_flat**2 / var + np.log(var) + np.log(2.0 * np.pi)))
    row["standardized_rmse"] = float(np.sqrt(np.mean((err_flat / np.sqrt(var)) ** 2)))
    row["coverage_1sigma"] = float(np.mean(abs_err <= sigma_flat))
    row["coverage_2sigma"] = float(np.mean(abs_err <= 2.0 * sigma_flat))
    row["coverage_3sigma"] = float(np.mean(abs_err <= 3.0 * sigma_flat))
    if np.std(sigma_flat) > eps and np.std(abs_err) > eps:
        row["uncertainty_error_corr"] = float(np.corrcoef(sigma_flat, abs_err)[0, 1])

    quantiles = np.linspace(0.0, 1.0, 11)
    edges = np.quantile(sigma_flat, quantiles)
    ece = 0.0
    total = 0
    for left, right in zip(edges[:-1], edges[1:]):
        if right <= left:
            continue
        mask = (sigma_flat >= left) & (sigma_flat <= right)
        count = int(mask.sum())
        if count == 0:
            continue
        bin_rmse = float(np.sqrt(np.mean(err_flat[mask] ** 2)))
        bin_sigma = float(np.mean(sigma_flat[mask]))
        ece += count * abs(bin_rmse - bin_sigma)
        total += count
    if total > 0:
        row["calibration_ece"] = float(ece / total)
    return row
