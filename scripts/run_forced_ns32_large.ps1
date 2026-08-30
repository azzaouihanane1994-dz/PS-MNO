$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}
& $Python (Join-Path $Root "scripts\run_seed_sweep.py") --config (Join-Path $Root "configs\forced_ns32_large_fourier.yaml") --seeds 20260827 20260828 20260829
& $Python (Join-Path $Root "scripts\run_seed_sweep.py") --config (Join-Path $Root "configs\forced_ns32_large_state_space.yaml") --seeds 20260827 20260828 20260829
& $Python (Join-Path $Root "scripts\run_seed_sweep.py") --config (Join-Path $Root "configs\forced_ns32_large_psmno.yaml") --seeds 20260827 20260828 20260829
