"""make_model(): the single entry point the runner (WS-B) uses to build a model."""

from __future__ import annotations

import inspect

from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.contracts import VARIANTS, StreamModel
from src.proposed.adapters import BASELINE_DEFAULTS, BaselineAdapter
from src.proposed.instrumented import InstrumentedSafe
from src.proposed.responses import (
    NoResponse,
    PartialResetResponse,
    ProtectResponse,
    PruneResponse,
    RecalibrateResponse,
    Response,
)

# Which response class each variant uses, and which keys of `params` it reads.
# Defaults for those keys live in the response classes (G=500, W=500, B=200, k=2).
_RESPONSES: dict[str, tuple[type[Response], tuple[str, ...]]] = {
    "R0": (NoResponse, ()),
    "R1": (ProtectResponse, ("grace_period",)),
    "R2": (PruneResponse, ("prune_window", "grace_period")),
    "R3": (RecalibrateResponse, ("recal_buffer",)),
    "R4": (PartialResetResponse, ("reset_keep_k",)),
}

# Keys of `params` that belong to WS-A's additions rather than to the original model.
# support_decay (lambda of decayed_support) is used by all of R0-R4.
RESPONSE_KEYS = frozenset(
    {"grace_period", "prune_window", "recal_buffer", "reset_keep_k", "support_decay"}
)

# Keyword arguments the original constructor really understands. It also accepts **kwargs
# and silently ignores anything else, so a typo such as "max_rule" would go unnoticed;
# we check the names here and fail loudly instead.
MODEL_KEYS = frozenset(
    name
    for name, p in inspect.signature(EvolvingNeuroFuzzyUnimSafe.__init__).parameters.items()
    if name not in ("self", "n_features", "n_classes") and p.kind is not p.VAR_KEYWORD
)


def make_model(variant: str, n_features: int, n_classes: int, params: dict) -> StreamModel:
    """Build the model for one experimental arm.

    variant: "baseline" (original class, untouched) or "R0".."R4" (detector + response).
    params:  one flat dict, the same for every variant, holding
             - arguments of the original model (they override max_rules=5, tau_merge=0.62),
             - response parameters (RESPONSE_KEYS).
             Each variant takes the response keys it needs and ignores those of the other
             variants, so the runner can pass the same dict to all arms. A key that is
             neither a model argument nor a response key raises ValueError.
             Pass {} to get the reference configuration.
    """
    if variant not in VARIANTS:
        # Fail loudly on typos instead of silently returning some default model.
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")

    params = dict(params or {})
    unknown = sorted(set(params) - MODEL_KEYS - RESPONSE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown params {unknown}; model keys: {sorted(MODEL_KEYS)}; "
            f"response keys: {sorted(RESPONSE_KEYS)}"
        )
    model_kwargs = {k: v for k, v in params.items() if k in MODEL_KEYS}

    if variant == "baseline":
        # The response keys do not apply to the original class and are dropped.
        return BaselineAdapter(n_features, n_classes, **model_kwargs)

    response_cls, response_keys = _RESPONSES[variant]
    response = response_cls(**{k: params[k] for k in response_keys if k in params})
    instrumented_kwargs = {**BASELINE_DEFAULTS, **model_kwargs}
    if "support_decay" in params:
        instrumented_kwargs["support_decay"] = params["support_decay"]
    return InstrumentedSafe(n_features, n_classes, response=response, **instrumented_kwargs)
