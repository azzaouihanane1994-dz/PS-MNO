from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .utils import command_output, latest_run_dir, save_json, system_report, write_yaml


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def prepare_run_dir(root: Path, cfg: dict[str, Any], config_path: Path) -> Path:
    project_name = str(cfg.get("project_name", "mno_experiment"))
    run_dir = latest_run_dir(root, project_name)
    for child in ["checkpoints", "tables", "plots", "predictions", "logs"]:
        (run_dir / child).mkdir(parents=True, exist_ok=True)
    write_yaml(cfg, run_dir / "config_resolved.yaml")
    if config_path.exists():
        (run_dir / "logs" / "config_source.txt").write_text(
            _relative_path(config_path, root),
            encoding="utf-8",
        )
    save_json(system_report(), run_dir / "system_report.json")
    python_exe = Path(sys.executable)
    freeze = command_output([str(python_exe), "-m", "pip", "freeze"], cwd=root)
    (run_dir / "environment_freeze.txt").write_text(freeze + "\n", encoding="utf-8")
    return run_dir


def save_predictions_h5(
    predictions: dict[str, dict[str, np.ndarray]],
    channels: list[str],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["channels"] = ",".join(channels)
        for model, data in predictions.items():
            grp = h5.create_group(model)
            for key, value in data.items():
                grp.create_dataset(key, data=value, compression="gzip")


def save_tables(
    history: pd.DataFrame,
    rollout: pd.DataFrame,
    summary: pd.DataFrame,
    model_info: pd.DataFrame,
    run_dir: Path,
    summary_by_reynolds: pd.DataFrame | None = None,
) -> None:
    table_dir = run_dir / "tables"
    history.to_csv(table_dir / "training_history.csv", index=False)
    rollout.to_csv(table_dir / "rollout_metrics.csv", index=False)
    summary.to_csv(table_dir / "metrics_summary.csv", index=False)
    if summary_by_reynolds is not None and not summary_by_reynolds.empty:
        summary_by_reynolds.to_csv(table_dir / "metrics_by_reynolds.csv", index=False)
    model_info.to_csv(table_dir / "model_info.csv", index=False)
    save_json(summary.to_dict(orient="records"), table_dir / "metrics_summary.json")


def write_model_cards(
    model_info: pd.DataFrame,
    summary: pd.DataFrame,
    run_dir: Path,
) -> None:
    lines = [
        "# Model Cards",
        "",
        "All models consume a fixed history window and predict the next normalized field.",
        "Rollout metrics are computed autoregressively on unseen Reynolds-number regimes.",
        "",
    ]
    merged = model_info.merge(summary, on="model", how="left")
    for row in merged.to_dict(orient="records"):
        lines.extend(
            [
                f"## {row['model']}",
                f"- trainable parameters: {int(row.get('parameters', 0)):,}",
                f"- train time seconds: {row.get('train_seconds', 0.0):.3f}",
                f"- inference ms per step: {row.get('inference_ms_per_step', 0.0):.3f}",
                f"- mean relative L2: {row.get('relative_l2', float('nan')):.6f}",
                f"- mean spectrum error: {row.get('energy_spectrum_error', float('nan')):.6f}",
                f"- rollout stability: {row.get('rollout_stability', float('nan')):.3f}",
                "",
            ]
        )
    (run_dir / "model_cards.md").write_text("\n".join(lines), encoding="utf-8")


def write_scope_notes(run_dir: Path) -> None:
    notes = """# Scope Notes

Date checked: 2026-07-27.

Relevant recent work:

- MemNO: "On the Benefits of Memory for Modeling Time-Dependent PDEs" (arXiv:2409.02313, revised 2025-04-24) argues for explicit memory in PDE operator learning and combines S4-style memory with FNO.
- SS-NO: "Merging Memory and Space: A State Space Neural Operator" (arXiv:2507.23428, v5 revised 2026-03-05) combines state-space modeling, adaptive damping, and learnable frequency modulation for PDE benchmarks.
- Mamba Neural Operator (arXiv:2410.02113) studies state-space/Mamba-style operators versus Transformer surrogates for PDEs.
- IAFNO for turbulence (arXiv:2501.12740, journal reference Acta Mechanica Sinica 2026) shows strong long-horizon turbulence performance with implicit adaptive Fourier operators.
- IUFNO/channel-flow FNO work (arXiv:2403.03051) remains a relevant turbulence-specific baseline family.

Method summary:

The proposed `psmno` is a Prony Spectral Memory Neural Operator. It differs from plain FNO/AFNO by applying a bank of explicit learnable exponential history kernels before spectral branch mixing, then fuses current and memory states through cross-attention. The code also trains with physics consistency terms and exports uncertainty through a log-variance head plus optional MC dropout.

Evaluation scope:

The included experiments support controlled synthetic long-rollout comparisons and limited public-data validation. Stronger external claims require larger DNS validation and direct comparisons against official or carefully matched implementations of MemNO, SS-NO, IAFNO/IUFNO, and MambaNO.
"""
    (run_dir / "scope_notes.md").write_text(notes, encoding="utf-8")
