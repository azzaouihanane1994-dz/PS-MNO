# Prony Spectral Memory Neural Operators

This repository contains the code, experiment configurations, datasets, result summaries, figures, and manuscript for PS-MNO, a spectral neural operator with explicit Prony memory for controlled long-horizon flow rollout.

The repository is organized for reproducible local experiments:

- `src/mno/`: model, data, physics, training, metric, plotting, and artifact utilities.
- `configs/`: YAML configurations for the reported synthetic, public NS64, and JHTDB cutout experiments.
- `data/`: HDF5 datasets used by the included configurations.
- `results/`: summary tables and exported figures used for reporting.
- `paper/`: manuscript PDF, LaTeX source, references, and figure assets.
- `scripts/`: helper scripts for seeded runs, aggregation, and dataset derivation.

## Setup

Install dependencies in a Python environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CUDA is used when available. CPU execution is supported for small tests, but full experiments are substantially slower.

## Git LFS

The HDF5 datasets are tracked with Git LFS. Before the first commit:

```powershell
git lfs install
git lfs track "*.h5"
git add .gitattributes
```

The largest included dataset is slightly above the standard GitHub single-file limit, so LFS is required for a normal push.

## Quick Run

```powershell
.\.venv\Scripts\python.exe run_experiment.py --config configs\quick.yaml
```

Outputs are written to `artifacts/runs/<timestamp>_<project_name>/`.

## Main Configurations

```powershell
.\.venv\Scripts\python.exe run_experiment.py --config configs\forced_ns32_core.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\forced_ns32_ablation.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\forced_ns32_large_psmno.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\forced_ns32_large_fourier.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\forced_ns32_large_state_space.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\public_ns64.yaml
.\.venv\Scripts\python.exe run_experiment.py --config configs\jhtdb_plane64_dt40.yaml
```

For repeated seeds:

```powershell
.\.venv\Scripts\python.exe scripts\run_seed_sweep.py --config configs\forced_ns32_large_psmno.yaml --seeds 20260827 20260828 20260829
```

For the JHTDB configuration, set `JHTDB_TOKEN` when regenerating the dataset. The included `data/jhtdb_plane64_dt40.h5` file can be used without downloading new cutouts.

## Results

The summary tables in `results/summaries/` correspond to the reported manuscript experiments. The exported figures in `results/figures/` provide the main rollout, spectrum, memory-kernel, field, and calibration diagnostics.

## Citation

Use `CITATION.cff` when citing this repository.
