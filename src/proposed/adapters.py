"""Adapters that make existing classes fit the StreamModel contract (src/contracts.py)."""

from __future__ import annotations

import numpy as np

from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe

# Hyperparameters used by the upstream exp_sota_comparison.py for the Safe model.
# Everything else stays at the class defaults (docs/DECISIONS.md, 2026-11-12).
BASELINE_DEFAULTS = {"max_rules": 5, "tau_merge": 0.62}


class BaselineAdapter:
    """The untouched original model behind the StreamModel interface.

    The original class works on batches: ``predict(X)`` and ``partial_fit(X, y)``.
    This adapter only reshapes one sample into a batch of size 1 and forwards the call,
    so its behaviour is identical to the original (checked by
    tests/test_baseline_equivalence.py). It adds no logic of its own.
    """

    def __init__(self, n_features: int, n_classes: int, **model_kwargs):
        kwargs = {**BASELINE_DEFAULTS, **model_kwargs}
        self.model = EvolvingNeuroFuzzyUnimSafe(
            n_features=n_features, n_classes=n_classes, **kwargs
        )
        # The original class records no structural events, so this list stays empty.
        self.events: list[dict] = []

    @property
    def n_rules_(self) -> int:
        return self.model.n_rules_

    def predict_one(self, x: np.ndarray) -> int:
        # TEST step: predict() only reads the rule base, it does not modify the model.
        X = np.asarray(x, dtype=float).reshape(1, -1)
        return int(self.model.predict(X)[0])

    def learn_one(self, x: np.ndarray, y: int) -> None:
        # TRAIN step: the runner calls this only after the prediction was recorded.
        X = np.asarray(x, dtype=float).reshape(1, -1)
        self.model.partial_fit(X, np.asarray([int(y)], dtype=int))

    def on_drift(self, t: int) -> None:
        # The baseline has no drift response: alarms are ignored on purpose.
        return None
