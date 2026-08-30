from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _spectral_grid(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = 2.0 * np.pi / n
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    k2[0, 0] = 1.0
    return kx.astype(np.float64), ky.astype(np.float64), k2.astype(np.float64)


def _velocity_from_vorticity(
    w: np.ndarray, kx: np.ndarray, ky: np.ndarray, k2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    w_hat = np.fft.fft2(w)
    psi_hat = w_hat / k2
    psi_hat[0, 0] = 0.0
    u = np.fft.ifft2(1j * ky * psi_hat).real
    v = np.fft.ifft2(-1j * kx * psi_hat).real
    return u.astype(np.float32), v.astype(np.float32)


def _finite_field(field: np.ndarray, max_abs: float = 50.0) -> np.ndarray:
    field = np.nan_to_num(field, nan=0.0, posinf=max_abs, neginf=-max_abs)
    field = np.clip(field, -max_abs, max_abs)
    field -= field.mean()
    return field


def _default_forcing_modes() -> list[tuple[int, int]]:
    return [(0, 4), (1, 3), (-1, 3), (2, 2), (-2, 2)]


def _forcing_from_modes(
    n: int,
    modes: list[tuple[int, int]],
    phases: np.ndarray,
    forcing_amp: float,
) -> np.ndarray:
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    y = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    forcing = np.zeros((n, n), dtype=np.float64)
    for idx, (mx, my) in enumerate(modes):
        k_norm = max(1.0, float(mx * mx + my * my))
        forcing += np.sin(mx * xx + my * yy + phases[idx]) / k_norm**0.25
    forcing -= forcing.mean()
    forcing /= forcing.std() + 1e-6
    return forcing_amp * forcing


def _random_vorticity(
    n: int,
    rng: np.random.Generator,
    max_mode: int,
    mode_count: int = 10,
    spectrum_slope: float = 1.3,
) -> np.ndarray:
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    y = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    w = np.zeros((n, n), dtype=np.float64)
    modes = rng.integers(1, max_mode + 1, size=(mode_count, 2))
    for kx, ky in modes:
        phase = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.normal(0.0, 1.0) / (kx * kx + ky * ky) ** (spectrum_slope / 2.0)
        if rng.random() < 0.5:
            w += amp * np.sin(kx * xx + ky * yy + phase)
        else:
            w += amp * np.cos(kx * xx - ky * yy + phase)
    w -= w.mean()
    w /= w.std() + 1e-6
    return w


def _step_vorticity(
    w: np.ndarray,
    nu: float,
    dt: float,
    kx: np.ndarray,
    ky: np.ndarray,
    k2: np.ndarray,
    forcing_amp: float,
    forcing_phase: float,
    forcing_modes: list[tuple[int, int]] | None = None,
    forcing_phases: np.ndarray | None = None,
    drag: float = 0.0,
) -> np.ndarray:
    n = w.shape[0]
    u, v = _velocity_from_vorticity(w, kx, ky, k2)
    w_hat = np.fft.fft2(w)
    wx = np.fft.ifft2(1j * kx * w_hat).real
    wy = np.fft.ifft2(1j * ky * w_hat).real
    if forcing_modes and forcing_phases is not None:
        forcing = _forcing_from_modes(n, forcing_modes, forcing_phases, forcing_amp)
    else:
        y = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        _, yy = np.meshgrid(y, y, indexing="ij")
        forcing = forcing_amp * np.sin(4.0 * yy + forcing_phase)
    rhs_hat = np.fft.fft2(-(u * wx + v * wy) + forcing - drag * w)
    next_hat = (w_hat + dt * rhs_hat) / (1.0 + dt * nu * k2)
    cutoff = n // 3
    freq = np.fft.fftfreq(n) * n
    fx, fy = np.meshgrid(freq, freq, indexing="ij")
    next_hat[(np.abs(fx) > cutoff) | (np.abs(fy) > cutoff)] = 0.0
    next_hat[0, 0] = 0.0
    out = np.fft.ifft2(next_hat).real
    return _finite_field(out)


def _step_rayleigh_benard_toy(
    w: np.ndarray,
    theta: np.ndarray,
    nu: float,
    kappa: float,
    buoyancy: float,
    dt: float,
    kx: np.ndarray,
    ky: np.ndarray,
    k2: np.ndarray,
    forcing_amp: float,
    forcing_phase: float,
) -> tuple[np.ndarray, np.ndarray]:
    u, v = _velocity_from_vorticity(w, kx, ky, k2)
    w_hat = np.fft.fft2(w)
    th_hat = np.fft.fft2(theta)
    wx = np.fft.ifft2(1j * kx * w_hat).real
    wy = np.fft.ifft2(1j * ky * w_hat).real
    tx = np.fft.ifft2(1j * kx * th_hat).real
    ty = np.fft.ifft2(1j * ky * th_hat).real
    thermal_drive = buoyancy * tx
    y = np.linspace(0.0, 2.0 * np.pi, w.shape[0], endpoint=False)
    _, yy = np.meshgrid(y, y, indexing="ij")
    forcing = forcing_amp * np.sin(4.0 * yy + forcing_phase)
    rhs_w = np.fft.fft2(-(u * wx + v * wy) + thermal_drive + forcing)
    rhs_t = np.fft.fft2(-(u * tx + v * ty) + 0.05 * np.sin(yy))
    next_w = np.fft.ifft2((w_hat + dt * rhs_w) / (1.0 + dt * nu * k2)).real
    next_t = np.fft.ifft2((th_hat + dt * rhs_t) / (1.0 + dt * kappa * k2)).real
    return (_finite_field(next_w), _finite_field(next_t))


def simulate_trajectory(
    equation: str,
    n: int,
    timesteps: int,
    dt: float,
    reynolds: float,
    forcing_amp: float,
    seed: int,
    initial_modes: int,
    initial_mode_count: int = 10,
    initial_spectrum_slope: float = 1.3,
    forcing_modes: list[tuple[int, int]] | None = None,
    forcing_phase_speed: float = 0.0,
    forcing_phase_jitter: float = 0.0,
    drag: float = 0.0,
    spinup: int = 0,
    observation_noise: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    kx, ky, k2 = _spectral_grid(n)
    nu = 1.0 / float(reynolds)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    forcing_modes = forcing_modes or []
    forcing_phases = rng.uniform(0.0, 2.0 * np.pi, size=len(forcing_modes)) if forcing_modes else None
    w = _random_vorticity(n, rng, initial_modes, initial_mode_count, initial_spectrum_slope)
    theta = (
        _random_vorticity(n, rng, initial_modes, initial_mode_count, initial_spectrum_slope)
        if equation == "rayleigh_benard"
        else None
    )
    channels = 4 if equation == "rayleigh_benard" else 3
    fields = np.zeros((timesteps, channels, n, n), dtype=np.float32)
    total_steps = timesteps + max(0, int(spinup))
    write_idx = 0
    for t in range(total_steps):
        u, v = _velocity_from_vorticity(w, kx, ky, k2)
        if t >= spinup:
            frame = np.zeros((channels, n, n), dtype=np.float32)
            frame[0] = u
            frame[1] = v
            frame[2] = w.astype(np.float32)
            if theta is not None:
                frame[3] = theta.astype(np.float32)
            if observation_noise > 0:
                scale = frame.std(axis=(1, 2), keepdims=True) + 1e-6
                frame = frame + rng.normal(0.0, observation_noise, size=frame.shape).astype(np.float32) * scale
            fields[write_idx] = frame
            write_idx += 1
        if forcing_phases is not None:
            forcing_phases = forcing_phases + forcing_phase_speed * dt
            if forcing_phase_jitter > 0:
                forcing_phases = forcing_phases + rng.normal(0.0, forcing_phase_jitter, size=forcing_phases.shape)
        if theta is not None:
            w, theta = _step_rayleigh_benard_toy(
                w=w,
                theta=theta,
                nu=nu,
                kappa=nu / 0.71,
                buoyancy=0.15,
                dt=dt,
                kx=kx,
                ky=ky,
                k2=k2,
                forcing_amp=forcing_amp,
                forcing_phase=phase,
            )
        else:
            w = _step_vorticity(
                w,
                nu,
                dt,
                kx,
                ky,
                k2,
                forcing_amp,
                phase,
                forcing_modes=forcing_modes,
                forcing_phases=forcing_phases,
                drag=drag,
            )
    return fields


def _as_public_fno_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif isinstance(value, dict):
        tensor_values = [item for item in value.values() if hasattr(item, "shape")]
        if not tensor_values:
            raise ValueError("Downloaded public Navier-Stokes file did not contain a tensor.")
        value = tensor_values[0]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 4:
        raise ValueError(f"Expected a 4D public Navier-Stokes tensor, got shape {array.shape}.")
    return array


def _write_public_fno_navier_stokes_dataset(cfg: dict[str, Any], root: Path, path: Path) -> Path:
    data_cfg = cfg["data"]
    external_cfg = data_cfg.get("external", {})
    repo_id = str(external_cfg.get("repo_id", "abelsr1710/navier-stokes-2d-fno"))
    filename = str(external_cfg.get("filename", "navier_stokes_v1e-3_N1200_T20.pt"))
    cache_dir_cfg = external_cfg.get("cache_dir")
    cache_dir = None
    if cache_dir_cfg:
        cache_dir = Path(cache_dir_cfg)
        if not cache_dir.is_absolute():
            cache_dir = root / cache_dir

    try:
        import torch
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Public Navier-Stokes import requires huggingface_hub. "
            "Install Experimental/requirements.txt, then rerun with --regenerate-data."
        ) from exc

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    raw = _as_public_fno_array(torch.load(downloaded, map_location="cpu"))

    # Hugging Face FNO benchmark format is [N, X, Y, T]. Convert to project schema
    # [N, T, C, H, W]. If a different source uses [N, T, H, W], accept it too.
    timesteps = int(data_cfg.get("timesteps", raw.shape[-1]))
    if raw.shape[-1] >= timesteps:
        fields = raw[..., :timesteps].transpose(0, 3, 1, 2)[:, :, None]
    elif raw.shape[1] >= timesteps:
        fields = raw[:, :timesteps, None]
    else:
        raise ValueError(f"Could not infer time axis from public tensor shape {raw.shape}.")

    downsample = int(external_cfg.get("downsample", 1))
    if downsample > 1:
        fields = fields[..., ::downsample, ::downsample]

    max_samples = external_cfg.get("max_samples")
    if max_samples is not None:
        fields = fields[: int(max_samples)]

    total = fields.shape[0]
    default_train = max(1, int(0.8 * total))
    default_val = max(1, int(0.1 * total))
    train_count = int(external_cfg.get("train_count", default_train))
    val_count = int(external_cfg.get("val_count", default_val))
    test_count = int(external_cfg.get("test_count", total - train_count - val_count))
    if train_count + val_count + test_count > total:
        raise ValueError(
            "Public Navier-Stokes split counts exceed available samples: "
            f"{train_count}+{val_count}+{test_count}>{total}."
        )
    split_slices = {
        "train": slice(0, train_count),
        "val": slice(train_count, train_count + val_count),
        "test": slice(train_count + val_count, train_count + val_count + test_count),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    channels = ["w"]
    reynolds_value = float(external_cfg.get("reynolds_value", 1000.0))
    with h5py.File(path, "w") as h5:
        metadata: dict[str, Any] = {
            "equation": "public_fno_navier_stokes_vorticity",
            "source": "huggingface",
            "repo_id": repo_id,
            "filename": filename,
            "resolution": int(fields.shape[-1]),
            "timesteps": int(fields.shape[1]),
            "dt": float(data_cfg.get("dt", 1.0)),
            "channels": channels,
            "history": int(data_cfg["history"]),
            "pred_steps": int(data_cfg["pred_steps"]),
            "viscosity": float(external_cfg.get("viscosity", 1e-3)),
            "reynolds_value": reynolds_value,
            "splits": {
                "train": train_count,
                "val": val_count,
                "test": test_count,
            },
            "notes": "Converted from a public FNO 2D Navier-Stokes vorticity benchmark.",
        }
        h5.attrs["metadata"] = json.dumps(metadata)
        h5.attrs["channels"] = json.dumps(channels)
        for split, split_slice in split_slices.items():
            split_fields = fields[split_slice].astype(np.float32)
            grp = h5.create_group(split)
            grp.create_dataset("fields", data=split_fields, compression="gzip")
            grp.create_dataset(
                "reynolds",
                data=np.full(split_fields.shape[0], reynolds_value, dtype=np.float32),
            )
            grp.create_dataset(
                "seed",
                data=np.arange(split_slice.start or 0, split_slice.stop or 0, dtype=np.int64),
            )
    return path


def _write_jhtdb_isotropic_plane_dataset(cfg: dict[str, Any], root: Path, path: Path) -> Path:
    data_cfg = cfg["data"]
    external_cfg = data_cfg.get("external", {})
    dataset_title = str(external_cfg.get("dataset_title", "isotropic1024coarse"))
    token = str(external_cfg.get("auth_token", "env:JHTDB_TOKEN"))
    if token.startswith("env:"):
        env_name = token.split(":", 1)[1]
        token = os.environ.get(env_name, "").strip()
    if not token:
        token = "edu.jhu.pha.turbulence.testing-201406"
    output_cfg = external_cfg.get("client_output_path", "artifacts/external_cache/jhtdb")
    client_output = Path(output_cfg)
    if not client_output.is_absolute():
        client_output = root / client_output
    cache_dir = client_output / "plane_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    retries = int(external_cfg.get("download_retries", 4))
    retry_sleep = float(external_cfg.get("retry_sleep", 8.0))

    try:
        from givernylocal.turbulence_dataset import turb_dataset
        from givernylocal.turbulence_toolkit import getData
    except ImportError as exc:
        raise RuntimeError(
            "JHTDB import requires givernylocal. Install Experimental/requirements.txt, "
            "then rerun with --regenerate-data."
        ) from exc

    n = int(data_cfg.get("resolution", 16))
    timesteps = int(data_cfg.get("timesteps", 24))
    dt = float(data_cfg.get("dt", 0.002))
    spacing = float(external_cfg.get("spacing", 2.0 * np.pi / 1024.0))
    x0 = float(external_cfg.get("x0", 0.0))
    y0 = float(external_cfg.get("y0", 0.0))
    z_values = [float(value) for value in external_cfg.get("z_values", [0.0, 0.25, 0.50, 0.75, 1.00])]
    time_starts = [float(value) for value in external_cfg.get("time_starts", [1.0, 1.2, 1.4, 1.6, 1.8])]
    split_counts = external_cfg.get("split_counts", {"train": 3, "val": 1, "test": 1})
    total_needed = int(split_counts.get("train", 0)) + int(split_counts.get("val", 0)) + int(split_counts.get("test", 0))
    if len(z_values) < total_needed or len(time_starts) < total_needed:
        raise ValueError("JHTDB z_values and time_starts must cover all requested split trajectories.")

    xs = x0 + spacing * np.arange(n, dtype=np.float32)
    ys = y0 + spacing * np.arange(n, dtype=np.float32)
    points_template = np.asarray(
        [[float(x), float(y), 0.0] for y in ys for x in xs],
        dtype=np.float32,
    )
    if len(points_template) > 4096 and token == "edu.jhu.pha.turbulence.testing-201406":
        raise ValueError("The public JHTDB testing token is limited to <=4096 spatial points per request.")

    cube = turb_dataset(dataset_title, str(client_output), token)
    trajectories = []
    trajectory_meta = []
    for index in range(total_needed):
        points = points_template.copy()
        points[:, 2] = z_values[index]
        time_start = time_starts[index]
        time_end = time_start + dt * (timesteps - 1)
        cache_name = (
            f"{dataset_title}_n{n}_dt{dt:g}_t{time_start:g}_{time_end:g}_"
            f"z{z_values[index]:g}_x{x0:g}_y{y0:g}_h{timesteps}.npz"
        ).replace(".", "p")
        cache_path = cache_dir / cache_name
        if cache_path.exists():
            cached = np.load(cache_path)
            trajectory = cached["fields"].astype(np.float32)
            times = cached["times"].astype(np.float64)
        else:
            last_error: Exception | None = None
            for attempt in range(1, retries + 1):
                try:
                    results, times = getData(
                        cube,
                        "velocity",
                        time_start,
                        "none",
                        "none",
                        "field",
                        points,
                        option=[time_end, dt],
                        return_times=True,
                        verbose=False,
                    )
                    if len(results) != timesteps:
                        raise RuntimeError(
                            f"JHTDB returned {len(results)} time slices, expected {timesteps}."
                        )
                    frames = []
                    for frame in results:
                        values = frame[["ux", "uy", "uz"]].to_numpy(dtype=np.float32)
                        values = values.reshape(n, n, 3).transpose(2, 0, 1)
                        frames.append(values)
                    trajectory = np.stack(frames).astype(np.float32)
                    np.savez_compressed(cache_path, fields=trajectory, times=np.asarray(times))
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt == retries:
                        raise
                    time.sleep(retry_sleep * attempt)
            else:
                raise RuntimeError("JHTDB download failed without an exception.") from last_error
        trajectories.append(trajectory)
        trajectory_meta.append(
            {
                "z": z_values[index],
                "time_start": time_start,
                "time_end": float(times[-1]),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    channels = ["u", "v", "uz"]
    split_slices = {}
    start = 0
    for split in ["train", "val", "test"]:
        count = int(split_counts.get(split, 0))
        split_slices[split] = slice(start, start + count)
        start += count

    reynolds_value = float(external_cfg.get("reynolds_value", 433.0))
    fields_all = np.stack(trajectories).astype(np.float32)
    with h5py.File(path, "w") as h5:
        metadata: dict[str, Any] = {
            "equation": "jhtdb_isotropic1024coarse_plane_velocity",
            "source": "JHTDB",
            "dataset_title": dataset_title,
            "resolution": n,
            "timesteps": timesteps,
            "dt": dt,
            "channels": channels,
            "history": int(data_cfg["history"]),
            "pred_steps": int(data_cfg["pred_steps"]),
            "spacing": spacing,
            "reynolds_value": reynolds_value,
            "token": "public_testing_token" if token == "edu.jhu.pha.turbulence.testing-201406" else "user_token",
            "trajectories": trajectory_meta,
            "splits": {split: int(split_counts.get(split, 0)) for split in ["train", "val", "test"]},
            "notes": (
                "Downloaded with JHTDB givernylocal getData from 2D velocity planes. "
                "The public testing token limits each spatial request to <=4096 points."
            ),
        }
        h5.attrs["metadata"] = json.dumps(metadata)
        h5.attrs["channels"] = json.dumps(channels)
        for split, split_slice in split_slices.items():
            split_fields = fields_all[split_slice]
            grp = h5.create_group(split)
            grp.create_dataset("fields", data=split_fields, compression="gzip")
            grp.create_dataset(
                "reynolds",
                data=np.full(split_fields.shape[0], reynolds_value, dtype=np.float32),
            )
            grp.create_dataset(
                "seed",
                data=np.arange(split_slice.start or 0, split_slice.stop or 0, dtype=np.int64),
            )
    return path


def generate_hdf5_dataset(cfg: dict[str, Any], root: Path) -> Path:
    data_cfg = cfg["data"]
    path = Path(data_cfg["path"])
    if not path.is_absolute():
        path = root / path
    regenerate = bool(data_cfg.get("regenerate", False))
    if path.exists() and not regenerate:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    equation = str(data_cfg.get("equation", "navier_stokes"))
    if equation in {"hf_navier_stokes", "public_fno_navier_stokes", "hf_navier_stokes_vorticity"}:
        return _write_public_fno_navier_stokes_dataset(cfg, root, path)
    if equation in {"jhtdb_isotropic_plane", "jhtdb_isotropic1024coarse_plane"}:
        return _write_jhtdb_isotropic_plane_dataset(cfg, root, path)
    if equation not in {"navier_stokes", "rayleigh_benard"}:
        raise ValueError(f"Unsupported equation '{equation}'.")

    n = int(data_cfg["resolution"])
    timesteps = int(data_cfg["timesteps"])
    dt = float(data_cfg["dt"])
    forcing_amp = float(data_cfg.get("forcing_amp", 0.05))
    initial_modes = int(data_cfg.get("initial_modes", 5))
    initial_mode_count = int(data_cfg.get("initial_mode_count", 10))
    initial_spectrum_slope = float(data_cfg.get("initial_spectrum_slope", 1.3))
    forcing_cfg = data_cfg.get("forcing", {})
    if bool(forcing_cfg.get("multi_mode", False)):
        forcing_modes = [
            (int(pair[0]), int(pair[1]))
            for pair in forcing_cfg.get("modes", _default_forcing_modes())
        ]
    else:
        forcing_modes = []
    forcing_phase_speed = float(forcing_cfg.get("phase_speed", 0.0))
    forcing_phase_jitter = float(forcing_cfg.get("phase_jitter", 0.0))
    drag = float(data_cfg.get("drag", 0.0))
    spinup = int(data_cfg.get("spinup", 0))
    observation_noise = float(data_cfg.get("observation_noise", 0.0))
    base_seed = int(cfg.get("seed", 0))
    split_res = data_cfg["reynolds"]
    traj_per_re = data_cfg["trajectories_per_re"]
    channels = ["u", "v", "w", "theta"] if equation == "rayleigh_benard" else ["u", "v", "w"]

    with h5py.File(path, "w") as h5:
        metadata: dict[str, Any] = {
            "equation": equation,
            "resolution": n,
            "timesteps": timesteps,
            "dt": dt,
            "channels": channels,
            "history": int(data_cfg["history"]),
            "pred_steps": int(data_cfg["pred_steps"]),
            "reynolds": split_res,
            "trajectories_per_re": traj_per_re,
            "initial_mode_count": initial_mode_count,
            "initial_spectrum_slope": initial_spectrum_slope,
            "forcing": {
                "multi_mode": bool(forcing_modes),
                "modes": forcing_modes,
                "phase_speed": forcing_phase_speed,
                "phase_jitter": forcing_phase_jitter,
                "amplitude": forcing_amp,
            },
            "drag": drag,
            "spinup": spinup,
            "observation_noise": observation_noise,
        }
        h5.attrs["metadata"] = json.dumps(metadata)
        h5.attrs["channels"] = json.dumps(channels)
        for split, re_values in split_res.items():
            split_fields = []
            split_re = []
            split_seed = []
            for re_idx, reynolds in enumerate(re_values):
                count = int(traj_per_re.get(split, 1))
                for j in range(count):
                    seed = base_seed + 10000 * (re_idx + 1) + 97 * j + len(split)
                    fields = simulate_trajectory(
                        equation=equation,
                        n=n,
                        timesteps=timesteps,
                        dt=dt,
                        reynolds=float(reynolds),
                        forcing_amp=forcing_amp,
                        seed=seed,
                        initial_modes=initial_modes,
                        initial_mode_count=initial_mode_count,
                        initial_spectrum_slope=initial_spectrum_slope,
                        forcing_modes=forcing_modes,
                        forcing_phase_speed=forcing_phase_speed,
                        forcing_phase_jitter=forcing_phase_jitter,
                        drag=drag,
                        spinup=spinup,
                        observation_noise=observation_noise,
                    )
                    split_fields.append(fields)
                    split_re.append(float(reynolds))
                    split_seed.append(seed)
            grp = h5.create_group(split)
            grp.create_dataset("fields", data=np.stack(split_fields), compression="gzip")
            grp.create_dataset("reynolds", data=np.asarray(split_re, dtype=np.float32))
            grp.create_dataset("seed", data=np.asarray(split_seed, dtype=np.int64))
    return path
