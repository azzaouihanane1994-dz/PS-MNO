from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from .artifacts import (
    prepare_run_dir,
    save_predictions_h5,
    save_tables,
    write_model_cards,
    write_scope_notes,
)
from .data import compute_stats, load_metadata, make_dataloaders
from .metrics import (
    calibration_metrics,
    rollout_metrics,
    summarize_rollout,
    summarize_rollout_by_reynolds,
)
from .models import PROPOSED_NAMES, build_model
from .pde import generate_hdf5_dataset
from .physics import composite_loss
from .plotting import (
    plot_architecture_diagram,
    plot_calibration,
    plot_field_examples,
    plot_memory_kernels,
    plot_metric_bars,
    plot_rollout_curves,
    plot_spectra,
    plot_training_curves,
)
from .utils import count_parameters, get_device, save_json, set_seed, timer


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _mean_terms(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def _supports_amp(model: nn.Module, device: torch.device, cfg: dict[str, Any]) -> bool:
    if not (bool(cfg["train"].get("amp", True)) and device.type == "cuda"):
        return False
    return not any(param.is_complex() for param in model.parameters())


def _cfg_for_model(cfg: dict[str, Any], model_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    model_cfg = copy.deepcopy(cfg.get("models", {}))
    overrides = model_cfg.pop("overrides", {}) or {}
    override = copy.deepcopy(overrides.get(model_name, {}))

    train_override = override.pop("train", None)
    if override:
        model_cfg.update(override)

    run_cfg = copy.deepcopy(cfg)
    run_cfg["models"] = model_cfg
    if train_override:
        run_cfg.setdefault("train", {}).update(train_override)
    return model_cfg, run_cfg


def _seed_for_model(base_seed: int, model_name: str) -> int:
    seed_name = "psmno_plus" if model_name.startswith("psmno_plus") else model_name
    digest = hashlib.sha256(seed_name.encode("utf-8")).hexdigest()
    return int(base_seed) + int(digest[:8], 16) % 1_000_000


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for key, value in state.items():
            value = value.detach()
            if key not in self.shadow or self.shadow[key].shape != value.shape:
                self.shadow[key] = value.clone()
            elif torch.is_floating_point(value) or torch.is_complex(value):
                self.shadow[key].mul_(self.decay).add_(value, alpha=1.0 - self.decay)
            else:
                self.shadow[key] = value.clone()

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {key: value.detach().clone() for key, value in self.shadow.items()}

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


def _sequence_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    stats: dict[str, np.ndarray],
    cfg: dict[str, Any],
    channels: list[str],
    model_name: str,
) -> tuple[torch.Tensor, dict[str, float], np.ndarray | None]:
    context = batch["x"]
    targets = batch["y"]
    params = batch["params"]
    losses = []
    terms = []
    kernel = None
    for step in range(targets.shape[1]):
        output = model(context, params)
        loss, parts = composite_loss(
            output=output,
            target_norm=targets[:, step],
            prev_norm=context[:, -1],
            params=params,
            stats=stats,
            cfg=cfg,
            channels=channels,
            model_name=model_name,
        )
        losses.append(loss)
        terms.append(parts)
        if "memory_kernels" in output:
            kernel = output["memory_kernels"].detach().float().cpu().numpy()
        context = torch.cat([context[:, 1:], output["mean"].unsqueeze(1)], dim=1)
    return torch.stack(losses).mean(), _mean_terms(terms), kernel


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    stats: dict[str, np.ndarray],
    cfg: dict[str, Any],
    channels: list[str],
    model_name: str,
    use_amp: bool,
) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        batch = _move_batch(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _, terms, _ = _sequence_loss(model, batch, stats, cfg, channels, model_name)
        rows.append(terms)
    return _mean_terms(rows)


def train_one_model(
    model: nn.Module,
    model_name: str,
    loaders: dict[str, torch.utils.data.DataLoader],
    device: torch.device,
    stats: dict[str, np.ndarray],
    cfg: dict[str, Any],
    channels: list[str],
    run_dir: Path,
) -> tuple[pd.DataFrame, float, np.ndarray | None]:
    trainable = getattr(model, "trainable", True) and any(p.requires_grad for p in model.parameters())
    epochs = int(cfg["train"].get("epochs", 1))
    if not trainable or epochs <= 0:
        val_terms = _validate(
            model,
            loaders["val"],
            device,
            stats,
            cfg,
            channels,
            model_name,
            use_amp=False,
        )
        row = {"model": model_name, "epoch": 0, "train_loss": math.nan, "val_loss": val_terms.get("loss", math.nan)}
        return pd.DataFrame([row]), 0.0, None

    lr = float(cfg["train"].get("lr", 1e-3))
    weight_decay = float(cfg["train"].get("weight_decay", 1e-4))
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    use_amp = _supports_amp(model, device, cfg)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    ema_decay = float(cfg["train"].get("ema_decay", 0.0))
    ema = ExponentialMovingAverage(model, ema_decay) if 0.0 < ema_decay < 1.0 else None
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history_rows = []
    last_kernel = None

    with timer() as train_timer:
        for epoch in range(1, epochs + 1):
            model.train()
            train_terms = []
            progress = tqdm(
                loaders["train"],
                desc=f"{model_name} epoch {epoch}/{epochs}",
                leave=False,
                disable=bool(cfg["train"].get("disable_progress", False)),
            )
            for batch in progress:
                batch = _move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    loss, terms, kernel = _sequence_loss(model, batch, stats, cfg, channels, model_name)
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)
                train_terms.append(terms)
                last_kernel = kernel if kernel is not None else last_kernel
                progress.set_postfix(loss=f"{terms['loss']:.4f}")
            scheduler.step()
            train_avg = _mean_terms(train_terms)
            if ema is not None:
                raw_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                ema.copy_to(model)
                val_avg = _validate(
                    model,
                    loaders["val"],
                    device,
                    stats,
                    cfg,
                    channels,
                    model_name,
                    use_amp=use_amp,
                )
                model.load_state_dict(raw_state, strict=True)
                candidate_state = ema.state_dict()
            else:
                val_avg = _validate(
                    model,
                    loaders["val"],
                    device,
                    stats,
                    cfg,
                    channels,
                    model_name,
                    use_amp=use_amp,
                )
                candidate_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            history_rows.append(
                {
                    "model": model_name,
                    "epoch": epoch,
                    "train_loss": train_avg.get("loss", math.nan),
                    "val_loss": val_avg.get("loss", math.nan),
                    "train_data": train_avg.get("data", math.nan),
                    "val_data": val_avg.get("data", math.nan),
                    "train_mse": train_avg.get("mse", math.nan),
                    "val_mse": val_avg.get("mse", math.nan),
                    "train_nll": train_avg.get("nll", math.nan),
                    "val_nll": val_avg.get("nll", math.nan),
                    "train_divergence": train_avg.get("divergence", math.nan),
                    "val_divergence": val_avg.get("divergence", math.nan),
                    "train_spectrum": train_avg.get("spectrum", math.nan),
                    "val_spectrum": val_avg.get("spectrum", math.nan),
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )
            if val_avg.get("loss", float("inf")) < best_loss:
                best_loss = val_avg["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in candidate_state.items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    checkpoint = {
        "model_state": model.state_dict(),
        "model_name": model_name,
        "config": cfg,
        "channels": channels,
        "stats": {"mean": stats["mean"].tolist(), "std": stats["std"].tolist()},
    }
    torch.save(checkpoint, run_dir / "checkpoints" / f"{model_name}.pt")
    return pd.DataFrame(history_rows), float(train_timer["seconds"]), last_kernel


def _normalize_raw(raw: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    return (raw - stats["mean"][None, :, None, None]) / stats["std"][None, :, None, None]


def _denormalize_raw(norm: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    return norm * stats["std"][None, :, None, None] + stats["mean"][None, :, None, None]


@torch.no_grad()
def rollout_one_trajectory(
    model: nn.Module,
    model_name: str,
    initial: np.ndarray,
    reynolds: float,
    steps: int,
    stats: dict[str, np.ndarray],
    device: torch.device,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    params_np = np.asarray([[reynolds / 1000.0, (1.0 / reynolds) * 100.0]], dtype=np.float32)
    context_np = _normalize_raw(initial.astype(np.float32), stats)
    context = torch.from_numpy(context_np[None]).to(device)
    params = torch.from_numpy(params_np).to(device)
    use_amp = _supports_amp(model, device, cfg)
    requested_samples = int(cfg.get("eval", {}).get("mc_dropout_samples", 1))
    use_mc = model_name in PROPOSED_NAMES and requested_samples > 1
    samples = requested_samples if use_mc else 1
    pred_norm = []
    uncert_norm = []
    last_kernel = None
    was_training = model.training
    for _ in range(steps):
        means = []
        variances = []
        if use_mc:
            model.train()
        else:
            model.eval()
        for _sample in range(samples):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                output = model(context, params)
            means.append(output["mean"].float())
            if "logvar" in output:
                variances.append(torch.exp(output["logvar"].float()))
            if "memory_kernels" in output:
                last_kernel = output["memory_kernels"].detach().float().cpu().numpy()
        stack = torch.stack(means, dim=0)
        mean = stack.mean(dim=0)
        if samples > 1:
            var = stack.var(dim=0, unbiased=False)
            if variances:
                var = var + torch.stack(variances, dim=0).mean(dim=0)
            uncert_norm.append(var.sqrt().squeeze(0).cpu().numpy())
        elif variances:
            uncert_norm.append(variances[0].sqrt().squeeze(0).cpu().numpy())
        pred_norm.append(mean.squeeze(0).cpu().numpy())
        context = torch.cat([context[:, 1:], mean.unsqueeze(1)], dim=1)
    model.train(was_training)
    pred_arr = _denormalize_raw(np.stack(pred_norm), stats).astype(np.float32)
    if uncert_norm:
        std = stats["std"][None, :, None, None]
        uncert_arr = (np.stack(uncert_norm) * std).astype(np.float32)
    else:
        uncert_arr = None
    return pred_arr, uncert_arr, last_kernel


def evaluate_model(
    model: nn.Module,
    model_name: str,
    dataset: Any,
    channels: list[str],
    stats: dict[str, np.ndarray],
    device: torch.device,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float | str], float, np.ndarray | None]:
    model.eval()
    fields = dataset.fields
    reynolds = dataset.reynolds
    history = int(cfg["data"]["history"])
    rollout_steps = min(int(cfg.get("eval", {}).get("rollout_steps", 16)), fields.shape[1] - history)
    max_traj = min(int(cfg.get("eval", {}).get("max_trajectories", fields.shape[0])), fields.shape[0])
    pred_list = []
    true_list = []
    uncert_list = []
    rows = []
    last_kernel = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_seconds = 0.0
    for traj in range(max_traj):
        initial = fields[traj, :history]
        truth = fields[traj, history : history + rollout_steps]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        with timer() as roll_timer:
            pred, uncert, kernel = rollout_one_trajectory(
                model=model,
                model_name=model_name,
                initial=initial,
                reynolds=float(reynolds[traj]),
                steps=rollout_steps,
                stats=stats,
                device=device,
                cfg=cfg,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        total_seconds += float(roll_timer["seconds"])
        last_kernel = kernel if kernel is not None else last_kernel
        pred_list.append(pred)
        true_list.append(truth.astype(np.float32))
        if uncert is None:
            uncert = np.zeros_like(pred, dtype=np.float32)
        uncert_list.append(uncert)
        traj_reynolds = float(reynolds[traj])
        rows.append(
            rollout_metrics(
                pred,
                truth,
                channels,
                model_name,
                trajectory=traj,
                reynolds=traj_reynolds,
            )
        )
    inference_ms = 1000.0 * total_seconds / max(1, max_traj * rollout_steps)
    pred_store = {
        "predictions": np.stack(pred_list).astype(np.float32),
        "truth": np.stack(true_list).astype(np.float32),
        "uncertainty_std": np.stack(uncert_list).astype(np.float32),
        "reynolds": reynolds[:max_traj].astype(np.float32),
        "trajectory_index": np.arange(max_traj, dtype=np.int64),
    }
    calibration = calibration_metrics(
        pred_store["predictions"],
        pred_store["truth"],
        pred_store["uncertainty_std"],
        model_name,
    )
    return pd.concat(rows, ignore_index=True), pred_store, calibration, inference_ms, last_kernel


def export_dataset_preview(h5_path: Path, run_dir: Path) -> None:
    with h5py.File(h5_path, "r") as h5:
        preview = {
            split: {
                "fields_shape": list(h5[f"{split}/fields"].shape),
                "reynolds": h5[f"{split}/reynolds"][:].tolist(),
            }
            for split in ["train", "val", "test"]
            if split in h5
        }
    save_json(preview, run_dir / "dataset_preview.json")


def run_experiment(cfg: dict[str, Any], root: Path, config_path: Path) -> Path:
    set_seed(int(cfg.get("seed", 0)))
    run_dir = prepare_run_dir(root, cfg, config_path)
    data_path = generate_hdf5_dataset(cfg, root)
    export_dataset_preview(data_path, run_dir)
    metadata = load_metadata(data_path)
    save_json(metadata, run_dir / "dataset_metadata.json")
    stats = compute_stats(data_path, run_dir / "normalization_stats.json")
    loaders, datasets = make_dataloaders(data_path, cfg, stats)
    channels = metadata["channels"]
    in_channels = len(channels)
    out_channels = in_channels
    param_dim = 2
    device = get_device(bool(cfg["train"].get("prefer_cuda", True)))
    model_names = [str(name).lower() for name in cfg["models"]["names"]]
    history = int(cfg["data"]["history"])
    base_seed = int(cfg.get("seed", 0))

    history_frames = []
    rollout_frames = []
    calibration_rows = []
    prediction_store: dict[str, dict[str, np.ndarray]] = {}
    model_rows = []
    proposed_kernel = None

    for model_name in model_names:
        set_seed(_seed_for_model(base_seed, model_name))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model_cfg, model_run_cfg = _cfg_for_model(cfg, model_name)
        model = build_model(
            model_name,
            in_channels=in_channels,
            out_channels=out_channels,
            history=history,
            param_dim=param_dim,
            model_cfg=model_cfg,
        ).to(device)
        params = count_parameters(model)
        history_df, train_seconds, train_kernel = train_one_model(
            model=model,
            model_name=model_name,
            loaders=loaders,
            device=device,
            stats=stats,
            cfg=model_run_cfg,
            channels=channels,
            run_dir=run_dir,
        )
        eval_df, pred_data, calibration, inference_ms, eval_kernel = evaluate_model(
            model=model,
            model_name=model_name,
            dataset=datasets["test"],
            channels=channels,
            stats=stats,
            device=device,
            cfg=model_run_cfg,
        )
        peak_memory = (
            torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
        )
        model_rows.append(
            {
                "model": model_name,
                "parameters": params,
                "train_seconds": train_seconds,
                "inference_ms_per_step": inference_ms,
                "gpu_peak_memory_mb": float(peak_memory),
                "device": str(device),
            }
        )
        history_frames.append(history_df)
        rollout_frames.append(eval_df)
        calibration_rows.append(calibration)
        prediction_store[model_name] = pred_data
        if model_name in PROPOSED_NAMES:
            proposed_kernel = eval_kernel if eval_kernel is not None else train_kernel
            if proposed_kernel is not None:
                np.save(run_dir / "predictions" / f"{model_name}_memory_kernels.npy", proposed_kernel)

    history_all = pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame()
    rollout_all = pd.concat(rollout_frames, ignore_index=True) if rollout_frames else pd.DataFrame()
    calibration_all = pd.DataFrame(calibration_rows)
    summary = summarize_rollout(rollout_all) if not rollout_all.empty else pd.DataFrame()
    summary_by_reynolds = (
        summarize_rollout_by_reynolds(rollout_all) if not rollout_all.empty else pd.DataFrame()
    )
    model_info = pd.DataFrame(model_rows)
    leaderboard = summary.merge(model_info, on="model", how="left") if not summary.empty else model_info
    save_tables(history_all, rollout_all, summary, model_info, run_dir, summary_by_reynolds)
    calibration_all.to_csv(run_dir / "tables" / "calibration_summary.csv", index=False)
    leaderboard.sort_values("relative_l2" if "relative_l2" in leaderboard else "model").to_csv(
        run_dir / "tables" / "leaderboard.csv",
        index=False,
    )
    save_predictions_h5(prediction_store, channels, run_dir / "predictions" / "rollouts.h5")
    plot_training_curves(history_all, run_dir / "plots")
    plot_metric_bars(summary, run_dir / "plots")
    plot_calibration(calibration_all, run_dir / "plots")
    plot_rollout_curves(rollout_all, run_dir / "plots")
    plot_field_examples(prediction_store, channels, run_dir / "plots")
    plot_spectra(prediction_store, channels, run_dir / "plots")
    plot_memory_kernels(proposed_kernel, run_dir / "plots")
    plot_architecture_diagram(run_dir / "plots")
    write_model_cards(model_info, summary, run_dir)
    write_scope_notes(run_dir)
    save_json(
        {
            "run_dir": _relative_path(run_dir, root),
            "data_path": _relative_path(data_path, root),
            "device": str(device),
            "models": model_names,
            "primary_tables": [
                "tables/leaderboard.csv",
                "tables/metrics_summary.csv",
                "tables/rollout_metrics.csv",
                "tables/metrics_by_reynolds.csv",
                "tables/training_history.csv",
                "tables/model_info.csv",
                "tables/calibration_summary.csv",
            ],
            "primary_artifacts": [
                "predictions/rollouts.h5",
                "plots/*.png",
                "plots/*.pdf",
                "checkpoints/*.pt",
                "scope_notes.md",
            ],
        },
        run_dir / "run_manifest.json",
    )
    return run_dir
