from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mno.utils import read_yaml, write_yaml  # noqa: E402


def _completed(project_name: str, seed: int) -> Path | None:
    for run_dir in sorted((ROOT / "artifacts" / "runs").glob(f"*_{project_name}"), reverse=True):
        leaderboard = run_dir / "tables" / "leaderboard.csv"
        config = run_dir / "config_resolved.yaml"
        if not (leaderboard.exists() and config.exists()):
            continue
        resolved = read_yaml(config)
        if int(resolved.get("seed", -1)) == seed:
            return run_dir
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one config over multiple seeds.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--project-prefix",
        type=str,
        default=None,
        help="Prefix for generated project names. Defaults to the config project_name.",
    )
    parser.add_argument("--force", action="store_true", help="Rerun even if a seed already completed.")
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    base_cfg = read_yaml(config_path)
    project_prefix = args.project_prefix or str(base_cfg.get("project_name", config_path.stem))
    generated_dir = ROOT / "artifacts" / "generated_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        project_name = f"{project_prefix}_seed{seed}"
        completed = _completed(project_name, seed)
        if completed is not None and not args.force:
            print(f"Skipping seed {seed}; completed run exists: {completed}")
            continue

        cfg = dict(base_cfg)
        cfg["seed"] = seed
        cfg["project_name"] = project_name
        generated = generated_dir / f"{project_name}.yaml"
        write_yaml(cfg, generated)
        print(f"Running {project_name} from {generated}")
        subprocess.run(
            [sys.executable, str(ROOT / "run_experiment.py"), "--config", str(generated)],
            cwd=str(ROOT),
            check=True,
        )


if __name__ == "__main__":
    main()
