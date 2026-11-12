"""make_model(): the single entry point the runner (WS-B) uses to build a model."""

from __future__ import annotations

from src.contracts import VARIANTS, StreamModel
from src.proposed.adapters import BaselineAdapter


def make_model(variant: str, n_features: int, n_classes: int, params: dict) -> StreamModel:
    """Build the model for one experimental arm.

    variant: "baseline" (original class, untouched) or "R0".."R4" (detector + response, WS-A).
    params:  keyword arguments for the model; for "baseline" they override
             max_rules=5, tau_merge=0.62 (pass {} to get the reference configuration).
    """
    if variant not in VARIANTS:
        # Fail loudly on typos instead of silently returning some default model.
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if variant == "baseline":
        return BaselineAdapter(n_features, n_classes, **dict(params or {}))
    raise NotImplementedError("WS-A")
