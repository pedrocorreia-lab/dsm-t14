"""Each response changes the rule base as expected on small hand-made cases.

The hand-made cases drive the model at the level of ``_create_rule`` (with the clock
``model._t`` set by hand), so that the content of the rule base is fully known and the
only thing under test is which rule the cap deletes.
"""

import numpy as np
import pytest

from src.proposed.adapters import BASELINE_DEFAULTS
from src.proposed.instrumented import InstrumentedSafe
from src.proposed.responses import NoResponse, ProtectResponse


def _model_with_rules(response, supports, max_rules=None):
    """A model whose rule base has one rule per entry of `supports` (ids 0, 1, 2, ...),
    rule i born at step i. The rule base is exactly full unless max_rules is given.
    """
    model = InstrumentedSafe(
        2, 2, response=response, max_rules=max_rules if max_rules is not None else len(supports)
    )
    for i, support in enumerate(supports):
        model._t = i
        model._create_rule(np.array([0.1 * i, 0.0]), 0, sigma=0.1)
        model.rules[-1].support = support
    return model


def _create_at(model, t):
    """Create one new rule at step t (as _update_one would for a point in a new region)."""
    model._t = t
    model._create_rule(np.array([0.9, 0.9]), 1, sigma=0.1)


def _ids(model):
    return [r.rule_id for r in model.rules]


def _removed(model):
    return [ev["rule_id"] for ev in model.events if ev["event"] == "remove_cap"]


# ----------------------------------------------------------------------------------
# R1 - protect new rules
# ----------------------------------------------------------------------------------

def test_r0_cap_deletes_the_new_rule():
    # Reference behaviour (H1): the new rule has support 1, the lowest, and is deleted.
    model = _model_with_rules(NoResponse(), [5, 2, 9])
    model.on_drift(10)
    _create_at(model, 11)
    assert _ids(model) == [0, 1, 2]
    assert _removed(model) == [3]


def test_r1_protects_the_new_rule_and_deletes_the_weakest_old_one():
    model = _model_with_rules(ProtectResponse(grace_period=500), [5, 2, 9])
    model.on_drift(10)
    _create_at(model, 11)
    # Same situation as above, but the new rule (id 3) survives and the old rule with the
    # lowest support (id 1, support 2) is deleted instead.
    assert _ids(model) == [0, 2, 3]
    assert _removed(model) == [1]
    ev = model.events[-1]
    assert (ev["event"], ev["rule_id"], ev["rule_age"], ev["rule_support"]) == ("remove_cap", 1, 10, 2)


def test_r1_without_alarm_is_the_baseline():
    model = _model_with_rules(ProtectResponse(grace_period=500), [5, 2, 9])
    _create_at(model, 11)
    assert _ids(model) == [0, 1, 2]
    assert _removed(model) == [3]


def test_r1_rules_born_at_or_before_the_alarm_are_not_protected():
    model = _model_with_rules(ProtectResponse(grace_period=500), [5, 2, 9], max_rules=4)
    _create_at(model, 10)          # id 3, born at the alarm step itself (learn_one runs
    model.on_drift(10)             # before on_drift), support 1 -> not protected
    _create_at(model, 11)          # id 4, protected
    assert _ids(model) == [0, 1, 2, 4]
    assert _removed(model) == [3]


def test_r1_protection_expires_after_the_grace_period():
    response = ProtectResponse(grace_period=5)
    model = _model_with_rules(response, [5, 2, 9])
    model.on_drift(10)             # window = (10, 15]

    _create_at(model, 15)          # last protected step: id 3 kept, old id 1 deleted
    assert _ids(model) == [0, 2, 3]

    # After the window: id 3 (support 1) is no longer protected. The next new rule (id 4)
    # also has support 1; argmin takes the first minimum, so id 3 is the one deleted.
    _create_at(model, 16)
    assert _ids(model) == [0, 2, 4]
    assert _removed(model) == [1, 3]
    assert not response.is_protected(model.rules[-1], 16)


def test_r1_when_all_rules_are_protected_the_original_rule_applies():
    model = _model_with_rules(ProtectResponse(grace_period=500), [5, 2, 9])
    model.on_drift(10)
    for t in (11, 12, 13):         # the three old rules are deleted, weakest first
        _create_at(model, t)
    assert _removed(model) == [1, 0, 2]
    assert _ids(model) == [3, 4, 5]

    # Now every rule is protected. Give them different supports: the cap must fall back
    # to the baseline rule (lowest support of all), which here is the brand-new rule.
    for rule, support in zip(model.rules, [4, 3, 6]):
        rule.support = support
    _create_at(model, 14)
    assert _ids(model) == [3, 4, 5]
    assert _removed(model) == [1, 0, 2, 6]


def test_r1_second_alarm_inside_the_window_extends_it():
    response = ProtectResponse(grace_period=5)
    model = _model_with_rules(response, [5, 2, 9])
    model.on_drift(10)             # window = (10, 15]
    _create_at(model, 12)          # id 3 protected, id 1 deleted
    model.on_drift(14)             # still open -> window = (10, 19], id 3 stays protected
    assert (response.window_start, response.window_end) == (10, 19)
    _create_at(model, 18)          # id 4 protected too; weakest old rule (id 0) deleted
    assert _ids(model) == [2, 3, 4]

    model.on_drift(30)             # window was closed -> a new one: (30, 35]
    assert (response.window_start, response.window_end) == (30, 35)
    assert not response.is_protected(model.rules[1], 31)   # id 3 was born before 30


def test_r1_invalid_grace_period_fails_loudly():
    for bad in (0, -5, 2.5):
        with pytest.raises(ValueError, match="grace_period"):
            ProtectResponse(grace_period=bad)


def test_r1_identical_to_r0_until_the_first_alarm_then_keeps_new_rules():
    """End to end on a stream with a real abrupt drift and one alarm shortly after it."""
    from tests.test_proposed_instrumented import _sea_with_drift

    n, alarm_t, grace = 3000, 1550, 500
    X, y, n_classes = _sea_with_drift(n)
    r0 = InstrumentedSafe(X.shape[1], n_classes, response=NoResponse(), **BASELINE_DEFAULTS)
    r1 = InstrumentedSafe(
        X.shape[1], n_classes, response=ProtectResponse(grace_period=grace), **BASELINE_DEFAULTS
    )
    for t in range(n):
        p0, p1 = r0.predict_one(X[t]), r1.predict_one(X[t])
        if t <= alarm_t:
            assert p0 == p1, f"R1 differs from R0 before the alarm, at t={t}"
        r0.learn_one(X[t], int(y[t]))
        r1.learn_one(X[t], int(y[t]))
        if t == alarm_t:
            assert r0.events == r1.events      # same structural history so far
            r0.on_drift(t)
            r1.on_drift(t)
        assert r1.n_rules_ <= BASELINE_DEFAULTS["max_rules"]

    # Inside the window, R1 only deletes a rule born after the alarm when it had no choice,
    # i.e. after all pre-alarm rules were already gone (at most max_rules such deletions
    # can come first).
    window = [ev for ev in r1.events
              if ev["event"] == "remove_cap" and alarm_t < ev["t"] <= alarm_t + grace]
    born = [ev["t"] - ev["rule_age"] for ev in window]
    first_new = next((i for i, b in enumerate(born) if b > alarm_t), len(born))
    assert all(b <= alarm_t for b in born[:first_new])
    assert first_new <= BASELINE_DEFAULTS["max_rules"]
    assert all(b > alarm_t for b in born[first_new:])
