from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import pandas as pd


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _read_config_info(run_dir: Path) -> dict[str, int | str | None]:
    cfg_path = run_dir / "config_resolved.yaml"
    info: dict[str, int | str | None] = {"seed": None, "project_name": None}
    if not cfg_path.exists():
        return info
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("seed:"):
            try:
                info["seed"] = int(line.split(":", 1)[1].strip())
            except ValueError:
                info["seed"] = None
        elif line.startswith("project_name:"):
            info["project_name"] = line.split(":", 1)[1].strip()
    return info


def _summarize_rollout_by_reynolds(df: pd.DataFrame) -> pd.DataFrame:
    if "reynolds" not in df.columns:
        return pd.DataFrame()
    metrics = [
        col
        for col in [
            "rmse",
            "mae",
            "relative_l2",
            "ssim",
            "vorticity_rmse",
            "divergence_rmse",
            "energy_spectrum_error",
            "energy_ratio",
        ]
        if col in df.columns
    ]
    valid = df.dropna(subset=["reynolds"])
    if valid.empty:
        return pd.DataFrame()
    summary = valid.groupby(["model", "reynolds"], dropna=False)[metrics].mean().reset_index()
    if "stable" in valid.columns:
        stability = (
            valid.groupby(["model", "reynolds"], dropna=False)["stable"]
            .mean()
            .rename("rollout_stability")
            .reset_index()
        )
        summary = summary.merge(stability, on=["model", "reynolds"])
    return summary


def _rollout_with_reynolds(run_dir: Path) -> pd.DataFrame:
    rollout = pd.read_csv(run_dir / "tables" / "rollout_metrics.csv")
    if "reynolds" in rollout.columns and not rollout["reynolds"].isna().all():
        return rollout

    prediction_path = run_dir / "predictions" / "rollouts.h5"
    if not prediction_path.exists():
        return rollout
    with h5py.File(prediction_path, "r") as h5:
        mappings = {
            model: {
                int(index): float(reynolds)
                for index, reynolds in zip(
                    h5[model]["trajectory_index"][()],
                    h5[model]["reynolds"][()],
                )
            }
            for model in h5
        }
    rollout["reynolds"] = [
        mappings[str(model)][int(trajectory)]
        for model, trajectory in zip(rollout["model"], rollout["trajectory"])
    ]
    return rollout


def collect_runs(root: Path, contains: str, dedupe: bool) -> pd.DataFrame:
    rows = []
    for run_dir in sorted((root / "artifacts" / "runs").glob(f"*{contains}*")):
        table = run_dir / "tables" / "leaderboard.csv"
        if not table.exists():
            continue
        df = pd.read_csv(table)
        df["run_dir"] = _relative_path(run_dir, root)
        df["run_name"] = run_dir.name
        info = _read_config_info(run_dir)
        df["seed"] = info["seed"]
        df["project_name"] = info["project_name"]
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    if dedupe and {"model", "seed"}.issubset(out.columns):
        out = out.sort_values("run_name").drop_duplicates(["model", "seed"], keep="last")
    return out


def collect_reynolds_runs(root: Path, contains: str, dedupe: bool) -> pd.DataFrame:
    rows = []
    for run_dir in sorted((root / "artifacts" / "runs").glob(f"*{contains}*")):
        by_re_path = run_dir / "tables" / "metrics_by_reynolds.csv"
        if by_re_path.exists():
            df = pd.read_csv(by_re_path)
        elif (run_dir / "tables" / "rollout_metrics.csv").exists():
            df = _summarize_rollout_by_reynolds(_rollout_with_reynolds(run_dir))
        else:
            continue
        if df.empty:
            continue
        df["run_dir"] = _relative_path(run_dir, root)
        df["run_name"] = run_dir.name
        info = _read_config_info(run_dir)
        df["seed"] = info["seed"]
        df["project_name"] = info["project_name"]
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    if dedupe and {"model", "seed", "reynolds"}.issubset(out.columns):
        out = out.sort_values("run_name").drop_duplicates(["model", "seed", "reynolds"], keep="last")
    return out


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        col
        for col in [
            "rmse",
            "mae",
            "relative_l2",
            "ssim",
            "vorticity_rmse",
            "divergence_rmse",
            "energy_spectrum_error",
            "rollout_stability",
            "inference_ms_per_step",
        ]
        if col in df.columns
    ]
    grouped = df.groupby("model", dropna=False)[metrics]
    out = grouped.agg(["mean", "std", "count"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    out = out.reset_index()
    if "relative_l2_mean" in out.columns:
        out = out.sort_values("relative_l2_mean")
    return out


def summarize_by_reynolds(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        col
        for col in [
            "rmse",
            "mae",
            "relative_l2",
            "ssim",
            "vorticity_rmse",
            "divergence_rmse",
            "energy_spectrum_error",
            "rollout_stability",
        ]
        if col in df.columns
    ]
    grouped = df.groupby(["model", "reynolds"], dropna=False)[metrics]
    out = grouped.agg(["mean", "std", "count"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    out = out.reset_index()
    if "relative_l2_mean" in out.columns:
        out = out.sort_values(["reynolds", "relative_l2_mean"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate experiment leaderboards by model.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--contains", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--by-reynolds", action="store_true")
    parser.add_argument("--keep-duplicates", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir or root / "artifacts" / "summaries"
    output_dir.mkdir(parents=True, exist_ok=True)
    dedupe = not args.keep_duplicates
    raw = (
        collect_reynolds_runs(root, args.contains, dedupe)
        if args.by_reynolds
        else collect_runs(root, args.contains, dedupe)
    )
    if raw.empty:
        table_name = "metrics_by_reynolds.csv" if args.by_reynolds else "leaderboard.csv"
        raise SystemExit(f"No {table_name} files found for pattern '*{args.contains}*'.")
    summary = summarize_by_reynolds(raw) if args.by_reynolds else summarize(raw)
    suffix = "_by_reynolds" if args.by_reynolds else ""
    raw_path = output_dir / f"{args.contains}{suffix}_runs.csv"
    summary_path = output_dir / f"{args.contains}{suffix}_mean_std.csv"
    raw.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    metadata = {
        "contains": args.contains,
        "run_count": int(raw["run_dir"].nunique()),
        "rows": int(len(raw)),
        "raw": _relative_path(raw_path, root),
        "summary": _relative_path(summary_path, root),
    }
    (output_dir / f"{args.contains}_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
