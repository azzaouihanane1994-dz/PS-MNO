from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mno.train import run_experiment  # noqa: E402
from mno.utils import read_yaml  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Memory Neural Operator experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "quick.yaml",
        help="Path to a YAML experiment config.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model list overriding config.models.names.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed overriding config.seed.")
    parser.add_argument(
        "--project-name",
        type=str,
        default=None,
        help="Optional project name overriding config.project_name.",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Regenerate the dataset even if the HDF5 file already exists.",
    )
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    cfg = read_yaml(config_path)
    if args.models:
        cfg.setdefault("models", {})["names"] = args.models
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.project_name:
        cfg["project_name"] = args.project_name
    if args.regenerate_data:
        cfg.setdefault("data", {})["regenerate"] = True

    run_dir = run_experiment(cfg, ROOT, config_path)
    print(f"Experiment complete. Artifacts: {run_dir}")


if __name__ == "__main__":
    main()
