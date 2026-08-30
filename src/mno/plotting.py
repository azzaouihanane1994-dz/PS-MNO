from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches

from .metrics import radial_energy_spectrum


PSMNO_COLOR = "#d62728"
TRUTH_COLOR = "#111111"
MODEL_COLORS = {
    "psmno": PSMNO_COLOR,
    "psmno_no_memory": "#475569",
    "psmno_free_memory": "#dc2626",
    "psmno_no_attention": "#f97316",
    "psmno_no_refiner": "#a855f7",
    "psmno_no_uncertainty": "#0f766e",
    "psmno_no_physics": "#2563eb",
    "psmno_small_matched": "#991b1b",
    "psmno_plus": "#7f1d1d",
    "adaptive_prony_spectral_mno": "#7f1d1d",
    "apmno": "#7f1d1d",
    "prony_spectral_mno": PSMNO_COLOR,
    "mno": PSMNO_COLOR,
    "persistence": "#6b7280",
    "fno": "#1f77b4",
    "ffno": "#0f4c81",
    "afno": "#17becf",
    "unet": "#2ca02c",
    "pinn_unet": "#9467bd",
    "deeponet": "#8c564b",
    "transformer": "#ff7f0e",
    "gno": "#7f7f7f",
    "neuralode": "#bcbd22",
    "ssm": "#e377c2",
    "state_space": "#e377c2",
}
MODEL_LABELS = {
    "psmno": "PS-MNO",
    "psmno_no_memory": "PS-MNO no memory",
    "psmno_free_memory": "Free-lag memory",
    "psmno_no_attention": "No attention",
    "psmno_no_refiner": "No local refiner",
    "psmno_no_uncertainty": "No uncertainty",
    "psmno_no_physics": "No physics loss",
    "psmno_small_matched": "Small PS-MNO",
    "psmno_plus": "PS-MNO+",
    "adaptive_prony_spectral_mno": "PS-MNO+",
    "apmno": "PS-MNO+",
    "prony_spectral_mno": "PS-MNO",
    "mno": "PS-MNO",
    "persistence": "Persistence",
    "fno": "FNO",
    "ffno": "F-FNO reimpl.",
    "afno": "AFNO",
    "unet": "U-Net",
    "pinn_unet": "Physics U-Net",
    "deeponet": "DeepONet",
    "transformer": "Transformer",
    "gno": "Graph-kernel",
    "neuralode": "NeuralODE",
    "ssm": "State-space reimpl.",
    "state_space": "State-space reimpl.",
}
MODEL_MARKERS = {
    "psmno": "o",
    "psmno_no_memory": "s",
    "psmno_free_memory": "d",
    "psmno_no_attention": "^",
    "psmno_no_refiner": "v",
    "psmno_no_uncertainty": "X",
    "psmno_no_physics": "<",
    "psmno_small_matched": ">",
    "psmno_plus": "P",
    "adaptive_prony_spectral_mno": "P",
    "apmno": "P",
    "prony_spectral_mno": "o",
    "mno": "o",
    "persistence": "s",
    "fno": "^",
    "ffno": "8",
    "afno": "v",
    "unet": "D",
    "pinn_unet": "P",
    "deeponet": "X",
    "transformer": "*",
    "gno": "<",
    "neuralode": ">",
    "ssm": "h",
    "state_space": "h",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 22,
            "axes.labelsize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 15,
            "figure.titlesize": 24,
            "savefig.dpi": 250,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _model_color(model: str) -> str:
    return MODEL_COLORS.get(str(model).lower(), "#4b5563")


def _model_label(model: str) -> str:
    return MODEL_LABELS.get(str(model).lower(), str(model))


def _model_marker(model: str) -> str:
    return MODEL_MARKERS.get(str(model).lower(), "o")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_metric_bars(summary: pd.DataFrame, out_dir: Path) -> None:
    configure_matplotlib()
    metrics = ["relative_l2", "rmse", "energy_spectrum_error", "divergence_rmse", "rollout_stability"]
    for metric in metrics:
        if metric not in summary:
            continue
        data = summary.sort_values(metric, ascending=(metric != "rollout_stability"))
        fig, ax = plt.subplots(figsize=(12, 7))
        colors = [_model_color(model) for model in data["model"]]
        ax.bar([_model_label(model) for model in data["model"]], data[metric], color=colors)
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xlabel("Model")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        _save(fig, out_dir / f"bar_{metric}.png")


def plot_calibration(calibration: pd.DataFrame, out_dir: Path) -> None:
    configure_matplotlib()
    if calibration.empty or "coverage_1sigma" not in calibration:
        return
    data = calibration.dropna(subset=["coverage_1sigma", "coverage_2sigma", "coverage_3sigma"])
    if data.empty:
        return
    labels = [_model_label(model) for model in data["model"]]
    x = np.arange(len(data))
    width = 0.24
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.bar(x - width, data["coverage_1sigma"], width, label="1 sigma")
    ax.bar(x, data["coverage_2sigma"], width, label="2 sigma")
    ax.bar(x + width, data["coverage_3sigma"], width, label="3 sigma")
    for level, color in [(0.6827, "#475569"), (0.9545, "#64748b"), (0.9973, "#94a3b8")]:
        ax.axhline(level, color=color, linewidth=1.4, linestyle="--", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Empirical Coverage")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3)
    _save(fig, out_dir / "uncertainty_calibration.png")


def plot_rollout_curves(rollout: pd.DataFrame, out_dir: Path) -> None:
    configure_matplotlib()
    metrics = ["relative_l2", "energy_spectrum_error", "ssim"]
    for metric in metrics:
        if metric not in rollout:
            continue
        grouped = rollout.groupby(["model", "step"], as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(12, 7))
        for model, part in grouped.groupby("model"):
            key = str(model).lower()
            ax.plot(
                part["step"],
                part[metric],
                linewidth=3.4 if key == "psmno" else 2.4,
                color=_model_color(key),
                marker=_model_marker(key),
                markersize=9 if key == "psmno" else 7,
                label=_model_label(key),
                zorder=5 if key == "psmno" else 2,
            )
        ax.set_xlabel("Autoregressive Step")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.grid(alpha=0.25)
        ax.legend(ncol=2)
        _save(fig, out_dir / f"rollout_{metric}.png")


def plot_training_curves(history: pd.DataFrame, out_dir: Path) -> None:
    configure_matplotlib()
    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    for model, part in history.groupby("model"):
        key = str(model).lower()
        label = _model_label(key)
        color = _model_color(key)
        marker = _model_marker(key)
        ax.plot(part["epoch"], part["train_loss"], marker=marker, linewidth=2.8, color=color, label=f"{label} train")
        ax.plot(
            part["epoch"],
            part["val_loss"],
            marker=marker,
            linestyle="--",
            linewidth=2.8,
            color=color,
            label=f"{label} val",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    finite_loss = history[["train_loss", "val_loss"]].replace([np.inf, -np.inf], np.nan).to_numpy().ravel()
    finite_loss = finite_loss[np.isfinite(finite_loss)]
    if finite_loss.size and np.all(finite_loss > 0):
        ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    _save(fig, out_dir / "training_loss.png")


def plot_field_examples(
    predictions: dict[str, dict[str, np.ndarray]],
    channels: list[str],
    out_dir: Path,
    preferred_model: str = "psmno",
) -> None:
    configure_matplotlib()
    if not predictions:
        return
    model = preferred_model if preferred_model in predictions else sorted(predictions)[0]
    pred = predictions[model]["predictions"]
    true = predictions[model]["truth"]
    if pred.size == 0:
        return
    channel = channels.index("w") if "w" in channels else 0
    step = min(pred.shape[1] - 1, max(0, pred.shape[1] // 2))
    p = pred[0, step, channel]
    t = true[0, step, channel]
    err = p - t
    vmax = max(abs(t).max(), abs(p).max(), 1e-6)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    panels = [("Truth", t, -vmax, vmax), ("Prediction", p, -vmax, vmax), ("Error", err, -abs(err).max(), abs(err).max())]
    for ax, (title, image, vmin, vmax_i) in zip(axes, panels):
        im = ax.imshow(image.T, origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax_i)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"{_model_label(model)} {channels[channel]} field at rollout step {step + 1}")
    _save(fig, out_dir / f"field_example_{model}.png")


def plot_spectra(
    predictions: dict[str, dict[str, np.ndarray]],
    channels: list[str],
    out_dir: Path,
) -> None:
    configure_matplotlib()
    if not predictions:
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    truth_plotted = False
    for model, data in predictions.items():
        pred = data["predictions"]
        true = data["truth"]
        if pred.size == 0:
            continue
        step = pred.shape[1] - 1
        pred_spec = radial_energy_spectrum(pred[:, step], channels).mean(axis=0)
        true_spec = radial_energy_spectrum(true[:, step], channels, bins=pred_spec.shape[0]).mean(axis=0)
        k = np.arange(pred_spec.shape[0])
        if not truth_plotted:
            ax.loglog(k[1:], true_spec[1:] + 1e-12, color=TRUTH_COLOR, linewidth=3, label="Truth")
            truth_plotted = True
        key = str(model).lower()
        ax.loglog(
            k[1:],
            pred_spec[1:] + 1e-12,
            linewidth=3.2 if key == "psmno" else 2.2,
            color=_model_color(key),
            marker=_model_marker(key),
            markersize=7 if key == "psmno" else 5,
            markevery=max(1, len(k[1:]) // 6),
            label=_model_label(key),
            zorder=5 if key == "psmno" else 2,
        )
    ax.set_xlabel("Wavenumber")
    ax.set_ylabel("Energy Spectrum")
    ax.grid(alpha=0.25, which="both")
    ax.legend(ncol=2)
    _save(fig, out_dir / "energy_spectra_final_step.png")


def plot_memory_kernels(kernel: np.ndarray | None, out_dir: Path) -> None:
    configure_matplotlib()
    if kernel is None:
        return
    # kernel shape: rank, history, width
    curves = np.mean(np.abs(kernel), axis=-1)
    fig, ax = plt.subplots(figsize=(11, 7))
    for r, curve in enumerate(curves):
        ax.plot(np.arange(curve.shape[0]), curve, marker="o", linewidth=2.5, label=f"rank {r + 1}")
    ax.set_xlabel("History Index")
    ax.set_ylabel("Mean Absolute Kernel Weight")
    ax.set_title("Learned Prony Memory Kernels")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    _save(fig, out_dir / "prony_memory_kernels.png")


def plot_architecture_diagram(out_dir: Path) -> None:
    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_axis_off()

    boxes = [
        (0.04, 0.58, 0.14, 0.20, "History\n$u_{t-h+1:t}$"),
        (0.22, 0.58, 0.14, 0.20, "Grid and\nparameters"),
        (0.40, 0.58, 0.15, 0.20, "Lifting\n$E_\\theta$"),
        (0.61, 0.58, 0.17, 0.20, "Spectral\noperator blocks"),
        (0.82, 0.58, 0.14, 0.20, "Current\nstate $z_t$"),
        (0.40, 0.24, 0.15, 0.20, "Prony\nkernels $k_r$"),
        (0.61, 0.24, 0.17, 0.20, "Spectral\nmemory branches"),
        (0.82, 0.24, 0.14, 0.20, "Memory\nstate $m$"),
        (0.40, 0.02, 0.18, 0.16, "Cross-attention\nand gate"),
        (0.64, 0.02, 0.14, 0.16, "Residual\ndecoder"),
        (0.84, 0.02, 0.12, 0.16, "Next field\n$\\hat{u}_{t+1}$"),
    ]

    for x, y, w, h, text in boxes:
        face = "#fff2f2" if "Prony" in text or "PS-MNO" in text else "#f8fafc"
        edge = PSMNO_COLOR if "Prony" in text else "#334155"
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            linewidth=2.2,
            edgecolor=edge,
            facecolor=face,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=19, weight="bold")

    arrows = [
        ((0.18, 0.68), (0.22, 0.68)),
        ((0.36, 0.68), (0.40, 0.68)),
        ((0.55, 0.68), (0.61, 0.68)),
        ((0.78, 0.68), (0.82, 0.68)),
        ((0.475, 0.58), (0.475, 0.44)),
        ((0.55, 0.34), (0.61, 0.34)),
        ((0.78, 0.34), (0.82, 0.34)),
        ((0.89, 0.58), (0.49, 0.18)),
        ((0.89, 0.24), (0.49, 0.18)),
        ((0.58, 0.10), (0.64, 0.10)),
        ((0.78, 0.10), (0.84, 0.10)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "lw": 2.4, "color": "#475569", "shrinkA": 4, "shrinkB": 4},
        )

    ax.text(
        0.50,
        0.90,
        "Prony Spectral Memory Neural Operator (PS-MNO)",
        ha="center",
        va="center",
        fontsize=25,
        weight="bold",
        color=PSMNO_COLOR,
    )
    ax.text(
        0.50,
        0.84,
        "Explicit exponential memory kernels are learned jointly with spectral spatial operators and the rollout decoder.",
        ha="center",
        va="center",
        fontsize=17,
        color="#334155",
    )
    _save(fig, out_dir / "psmno_architecture.png")
