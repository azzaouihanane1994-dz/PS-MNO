from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .utils import save_json


class TurbulenceWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        h5_path: Path,
        split: str,
        history: int,
        pred_steps: int,
        stats: dict[str, np.ndarray],
    ) -> None:
        with h5py.File(h5_path, "r") as h5:
            self.fields = h5[f"{split}/fields"][:].astype(np.float32)
            self.reynolds = h5[f"{split}/reynolds"][:].astype(np.float32)
            self.channels = json.loads(h5.attrs["channels"])
        self.split = split
        self.history = history
        self.pred_steps = pred_steps
        self.mean = stats["mean"].astype(np.float32)
        self.std = stats["std"].astype(np.float32)
        self.indices: list[tuple[int, int]] = []
        usable = self.fields.shape[1] - history - pred_steps + 1
        for traj in range(self.fields.shape[0]):
            for t in range(max(0, usable)):
                self.indices.append((traj, t))

    def __len__(self) -> int:
        return len(self.indices)

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean[None, :, None, None]) / self.std[None, :, None, None]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        traj, t = self.indices[idx]
        x = self._normalize(self.fields[traj, t : t + self.history])
        y = self._normalize(
            self.fields[traj, t + self.history : t + self.history + self.pred_steps]
        )
        re = self.reynolds[traj]
        params = np.asarray([re / 1000.0, (1.0 / re) * 100.0], dtype=np.float32)
        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "params": torch.from_numpy(params),
            "reynolds": torch.tensor(re, dtype=torch.float32),
            "traj": torch.tensor(traj, dtype=torch.long),
            "time": torch.tensor(t, dtype=torch.long),
        }


def compute_stats(h5_path: Path, out_path: Path | None = None) -> dict[str, np.ndarray]:
    with h5py.File(h5_path, "r") as h5:
        fields = h5["train/fields"][:].astype(np.float32)
    mean = fields.mean(axis=(0, 1, 3, 4))
    std = fields.std(axis=(0, 1, 3, 4)) + 1e-6
    stats = {"mean": mean, "std": std}
    if out_path is not None:
        save_json({"mean": mean, "std": std}, out_path)
    return stats


def load_metadata(h5_path: Path) -> dict[str, Any]:
    with h5py.File(h5_path, "r") as h5:
        metadata = json.loads(h5.attrs["metadata"])
        metadata["channels"] = json.loads(h5.attrs["channels"])
        for split in ["train", "val", "test"]:
            if split in h5:
                metadata[f"{split}_shape"] = list(h5[f"{split}/fields"].shape)
                metadata[f"{split}_reynolds"] = h5[f"{split}/reynolds"][:].tolist()
    return metadata


def make_dataloaders(
    h5_path: Path,
    cfg: dict[str, Any],
    stats: dict[str, np.ndarray],
) -> tuple[dict[str, DataLoader], dict[str, TurbulenceWindowDataset]]:
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    history = int(data_cfg["history"])
    pred_steps = int(data_cfg["pred_steps"])
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg.get("num_workers", 0))
    datasets = {
        split: TurbulenceWindowDataset(h5_path, split, history, pred_steps, stats)
        for split in ["train", "val", "test"]
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
    }
    return loaders, datasets
