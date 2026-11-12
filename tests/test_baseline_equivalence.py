"""BaselineAdapter must behave exactly like the original class, step by step."""

import numpy as np
import pytest
from river.datasets import synth

from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.contracts import StreamModel
from src.proposed.factory import make_model

N_SAMPLES = 2000
SEED = 42


def _sea_stream(n: int, seed: int):
    """SEA stream from river as arrays, min-max scaled to [0, 1] like the upstream script."""
    X, y = [], []
    for x_dict, label in synth.SEA(variant=0, seed=seed).take(n):
        X.append([x_dict[k] for k in sorted(x_dict)])
        y.append(int(label))
    X = np.asarray(X, dtype=float)
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    return X, np.asarray(y, dtype=int)


def test_adapter_matches_original_step_by_step():
    X, y = _sea_stream(N_SAMPLES, SEED)
    n_features, n_classes = X.shape[1], 2

    adapter = make_model("baseline", n_features, n_classes, {})
    original = EvolvingNeuroFuzzyUnimSafe(
        n_features=n_features, n_classes=n_classes, max_rules=5, tau_merge=0.62
    )

    preds = []
    for t in range(N_SAMPLES):
        # Test-then-train on both models: predict first, then learn.
        y_hat_adapter = adapter.predict_one(X[t])
        y_hat_original = int(original.predict(X[t : t + 1])[0])
        assert y_hat_adapter == y_hat_original, f"prediction differs at t={t}"

        adapter.learn_one(X[t], int(y[t]))
        original.partial_fit(X[t : t + 1], y[t : t + 1])
        adapter.on_drift(t)  # must be a no-op for the baseline
        assert adapter.n_rules_ == original.n_rules_, f"n_rules_ differs at t={t}"
        preds.append(y_hat_adapter)

    assert adapter.events == []
    # Sanity: the comparison is not trivial (both classes predicted, several rules, learns SEA).
    assert set(preds) == {0, 1}
    assert adapter.n_rules_ > 1
    assert np.mean(np.asarray(preds) == y) > 0.6


def test_factory_contract():
    model = make_model("baseline", 3, 2, {})
    assert isinstance(model, StreamModel)
    assert model.model.max_rules == 5 and model.model.tau_merge == 0.62
    for variant in ["R0", "R1", "R2", "R3", "R4"]:
        with pytest.raises(NotImplementedError, match="WS-A"):
            make_model(variant, 3, 2, {})
    with pytest.raises(ValueError):
        make_model("R9", 3, 2, {})
