from __future__ import annotations

from typing import Any

from torch import nn

from .baselines import build_baseline
from .mno import build_mno


PROPOSED_NAMES = {
    "psmno",
    "mno",
    "prony_spectral_mno",
    "psmno_no_memory",
    "psmno_free_memory",
    "psmno_no_attention",
    "psmno_no_refiner",
    "psmno_no_uncertainty",
    "psmno_no_physics",
    "psmno_small_matched",
    "psmno_plus",
    "psmno_plus_no_adaptive",
    "psmno_plus_no_delta",
    "psmno_plus_no_skip",
    "psmno_plus_no_ema",
    "psmno_plus_rank2",
    "psmno_plus_rank8",
    "adaptive_prony_spectral_mno",
    "apmno",
}
ADAPTIVE_PROPOSED_NAMES = {
    "psmno_plus",
    "psmno_plus_no_adaptive",
    "psmno_plus_no_delta",
    "psmno_plus_no_skip",
    "psmno_plus_no_ema",
    "psmno_plus_rank2",
    "psmno_plus_rank8",
    "adaptive_prony_spectral_mno",
    "apmno",
}
PROPOSED_VARIANT_DEFAULTS = {
    "psmno_no_memory": {"use_memory": False},
    "psmno_free_memory": {"memory_kernel": "free"},
    "psmno_no_attention": {"use_attention": False},
    "psmno_no_refiner": {"use_local_refiner": False},
    "psmno_no_uncertainty": {"uncertainty": False},
    "psmno_small_matched": {"width": 24, "memory_rank": 4},
    "psmno_plus_no_adaptive": {"adaptive_memory": False},
    "psmno_plus_no_delta": {"delta_memory": False},
    "psmno_plus_no_skip": {"temporal_skip": False},
    "psmno_plus_no_ema": {},
    "psmno_plus_rank2": {"memory_rank": 2},
    "psmno_plus_rank8": {"memory_rank": 8},
}


def build_model(
    name: str,
    in_channels: int,
    out_channels: int,
    history: int,
    param_dim: int,
    model_cfg: dict[str, Any],
) -> nn.Module:
    normalized = name.lower()
    if normalized in PROPOSED_NAMES:
        cfg = dict(model_cfg)
        if normalized in ADAPTIVE_PROPOSED_NAMES:
            cfg.setdefault("adaptive_memory", True)
            cfg.setdefault("delta_memory", True)
            cfg.setdefault("temporal_skip", True)
            cfg.setdefault("uncertainty", True)
        cfg.update(PROPOSED_VARIANT_DEFAULTS.get(normalized, {}))
        return build_mno(in_channels, out_channels, history, param_dim, cfg)
    return build_baseline(normalized, in_channels, out_channels, history, param_dim, model_cfg)
