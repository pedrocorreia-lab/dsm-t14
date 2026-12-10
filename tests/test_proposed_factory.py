"""make_model builds every arm, with the right response and parameters, or fails loudly."""

import numpy as np
import pytest

from src import contracts
from src.contracts import EVENT_COLUMNS, VARIANTS, StreamModel
from src.proposed.adapters import BaselineAdapter
from src.proposed.factory import MODEL_KEYS, RESPONSE_KEYS, make_model
from src.proposed.instrumented import InstrumentedSafe
from src.proposed.responses import (
    NoResponse,
    PartialResetResponse,
    ProtectResponse,
    PruneResponse,
    RecalibrateResponse,
)
from tests.test_proposed_instrumented import _sea_with_drift

RESPONSE_CLASS = {
    "R0": NoResponse,
    "R1": ProtectResponse,
    "R2": PruneResponse,
    "R3": RecalibrateResponse,
    "R4": PartialResetResponse,
}

# One dict for all arms, as the runner would pass it from a config file.
ALL_PARAMS = {
    "max_rules": 4,
    "tau_merge": 0.5,
    "grace_period": 50,
    "prune_window": 60,
    "recal_buffer": 70,
    "reset_keep_k": 3,
    "support_decay": 0.9,
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_fulfils_the_stream_model_contract(variant):
    model = make_model(variant, 3, 2, {})
    assert isinstance(model, StreamModel)
    assert model.events == [] and model.n_rules_ == 0
    x = np.array([0.2, 0.5, 0.7])
    assert model.predict_one(x) == 0                  # empty rule base predicts class 0
    assert model.learn_one(x, 1) is None
    assert model.on_drift(0) is None
    assert model.n_rules_ == 1
    assert isinstance(model.predict_one(x), int)
    for ev in model.events:
        assert list(ev.keys()) == EVENT_COLUMNS


def test_baseline_is_the_untouched_adapter():
    model = make_model("baseline", 3, 2, {})
    assert isinstance(model, BaselineAdapter)
    assert (model.model.max_rules, model.model.tau_merge) == (5, 0.62)


@pytest.mark.parametrize("variant", sorted(RESPONSE_CLASS))
def test_reference_configuration(variant):
    model = make_model(variant, 3, 2, {})
    assert isinstance(model, InstrumentedSafe)
    assert type(model.response) is RESPONSE_CLASS[variant]
    assert (model.max_rules, model.tau_merge, model.support_decay) == (5, 0.62, 0.99)
    # Default response parameters (docs/DECISIONS.md, frozen 2026-12-01).
    defaults = {
        "R1": {"grace_period": 500},
        "R2": {"prune_window": 500, "grace_period": 500},
        "R3": {"recal_buffer": 200},
        "R4": {"reset_keep_k": 2},
    }.get(variant, {})
    for key, value in defaults.items():
        assert getattr(model.response, key) == value


@pytest.mark.parametrize("variant", sorted(RESPONSE_CLASS))
def test_the_same_params_dict_works_for_every_variant(variant):
    model = make_model(variant, 3, 2, ALL_PARAMS)
    assert (model.max_rules, model.tau_merge, model.support_decay) == (4, 0.5, 0.9)
    used = {
        "R0": [],
        "R1": ["grace_period"],
        "R2": ["prune_window", "grace_period"],
        "R3": ["recal_buffer"],
        "R4": ["reset_keep_k"],
    }[variant]
    for key in used:
        assert getattr(model.response, key) == ALL_PARAMS[key]
    # Keys of the other variants were ignored, not attached to this response.
    for key in set(RESPONSE_KEYS) - set(used) - {"support_decay"}:
        assert not hasattr(model.response, key)


def test_baseline_ignores_response_keys_but_takes_model_keys():
    model = make_model("baseline", 3, 2, ALL_PARAMS)
    assert (model.model.max_rules, model.model.tau_merge) == (4, 0.5)
    assert not hasattr(model.model, "grace_period")


def test_make_model_does_not_modify_the_params_dict():
    params = dict(ALL_PARAMS)
    make_model("R2", 3, 2, params)
    assert params == ALL_PARAMS
    assert make_model("R1", 3, 2, None).response.grace_period == 500   # None means {}


def test_models_do_not_share_state():
    a, b = make_model("R3", 2, 2, {}), make_model("R3", 2, 2, {})
    a.learn_one(np.array([0.1, 0.2]), 0)
    a.on_drift(0)
    assert b.events == [] and b.n_rules_ == 0 and len(b.response.buffer) == 0


@pytest.mark.parametrize("variant", VARIANTS)
def test_unknown_param_fails_loudly(variant):
    # The original constructor swallows unknown keyword arguments; make_model must not.
    for bad in ({"max_rule": 5}, {"grace": 100}, {"safe_threshold": 0.5}, {"n_features": 9}):
        with pytest.raises(ValueError, match="Unknown params"):
            make_model(variant, 3, 2, bad)


def test_unknown_variant_and_bad_values_fail_loudly():
    with pytest.raises(ValueError, match="Unknown variant"):
        make_model("R9", 3, 2, {})
    with pytest.raises(ValueError, match="grace_period"):
        make_model("R1", 3, 2, {"grace_period": 0})
    with pytest.raises(ValueError, match="support_decay"):
        make_model("R0", 3, 2, {"support_decay": 2.0})


def test_model_keys_are_the_original_constructor_arguments():
    assert {"max_rules", "tau_merge", "act_min_update", "forget_counts"} <= MODEL_KEYS
    assert not ({"self", "n_features", "n_classes", "kwargs"} & MODEL_KEYS)
    assert not (MODEL_KEYS & RESPONSE_KEYS)


def test_contracts_make_model_points_to_the_factory():
    assert isinstance(contracts.make_model("R4", 3, 2, {}).response, PartialResetResponse)


def test_r0_from_the_factory_equals_the_baseline_from_the_factory():
    n = 2000
    X, y, n_classes = _sea_with_drift(n)
    baseline = make_model("baseline", X.shape[1], n_classes, {})
    r0 = make_model("R0", X.shape[1], n_classes, {})
    for t in range(n):
        assert r0.predict_one(X[t]) == baseline.predict_one(X[t]), f"differs at t={t}"
        r0.learn_one(X[t], int(y[t]))
        baseline.learn_one(X[t], int(y[t]))
        if t % 400 == 399:
            r0.on_drift(t)
            baseline.on_drift(t)
        assert r0.n_rules_ == baseline.n_rules_, f"n_rules_ differs at t={t}"
    assert baseline.events == [] and len(r0.events) > 0
