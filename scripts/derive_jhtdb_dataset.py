from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _copy_attrs(src: h5py.File, dst: h5py.File, metadata: dict[str, Any], channels: list[str]) -> None:
    for key, value in src.attrs.items():
        if key not in {"metadata", "channels"}:
            dst.attrs[key] = value
    dst.attrs["metadata"] = json.dumps(metadata)
    dst.attrs["channels"] = json.dumps(channels)


def derive_dataset(
    source: Path,
    output: Path,
    time_stride: int,
    noise_std: float,
    seed: int,
    history: int | None,
    pred_steps: int | None,
) -> None:
    rng = np.random.default_rng(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as src, h5py.File(output, "w") as dst:
        channels = json.loads(src.attrs["channels"])
        metadata = json.loads(src.attrs["metadata"])
        base_dt = float(metadata.get("dt", 1.0))
        metadata.update(
            {
                "source_parent": source.name,
                "derived_from": metadata.get("source", "JHTDB"),
                "time_stride": int(time_stride),
                "dt": base_dt * int(time_stride),
                "observation_noise": float(noise_std),
                "derivation_seed": int(seed),
                "notes": (
                    str(metadata.get("notes", ""))
                    + " Derived by temporal subsampling and optional per-channel Gaussian noise."
                ).strip(),
            }
        )
        if history is not None:
            metadata["history"] = int(history)
        if pred_steps is not None:
            metadata["pred_steps"] = int(pred_steps)
        for split in ["train", "val", "test"]:
            if split not in src:
                continue
            group = dst.create_group(split)
            fields = src[f"{split}/fields"][:, ::time_stride].astype(np.float32)
            if noise_std > 0:
                scale = fields.std(axis=(1, 2, 3, 4), keepdims=True) + 1e-6
                fields = fields + rng.normal(0.0, noise_std, size=fields.shape).astype(np.float32) * scale
            group.create_dataset("fields", data=fields.astype(np.float32), compression="gzip")
            group.create_dataset("reynolds", data=src[f"{split}/reynolds"][:].astype(np.float32))
        metadata["timesteps"] = int(dst["train/fields"].shape[1])
        _copy_attrs(src, dst, metadata, channels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Derive coarser/noisy JHTDB HDF5 cutouts.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-stride", type=int, default=2)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument("--pred-steps", type=int, default=None)
    args = parser.parse_args()

    derive_dataset(
        source=args.source,
        output=args.output,
        time_stride=max(1, int(args.time_stride)),
        noise_std=max(0.0, float(args.noise_std)),
        seed=int(args.seed),
        history=args.history,
        pred_steps=args.pred_steps,
    )
    print(f"Derived dataset written to {args.output}")


if __name__ == "__main__":
    main()
