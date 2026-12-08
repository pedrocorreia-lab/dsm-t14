"""Each response changes the rule base as expected on small hand-made cases.

The hand-made cases drive the model at the level of ``_create_rule`` (with the clock
``model._t`` set by hand), so that the content of the rule base is fully known and the
only thing under test is which rule the cap deletes.
"""

import numpy as np
import pytest

from src.proposed.adapters import BASELINE_DEFAULTS
from src.proposed.instrumented import InstrumentedSafe
from src.proposed.responses import (
    NoResponse,
    PartialResetResponse,
    ProtectResponse,
    PruneResponse,
    RecalibrateResponse,
)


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


def _alarm(model, t):
    """Raise an alarm at step t in a hand-made case. The model checks that the runner's t
    equals its own clock (InstrumentedSafe.on_drift), so the clock is set to t first, as if
    sample t had just been learned."""
    model._t = t
    model.on_drift(t)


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
    _alarm(model, 10)
    _create_at(model, 11)
    assert _ids(model) == [0, 1, 2]
    assert _removed(model) == [3]


def test_r1_protects_the_new_rule_and_deletes_the_weakest_old_one():
    model = _model_with_rules(ProtectResponse(grace_period=500), [5, 2, 9])
    _alarm(model, 10)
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
    _alarm(model, 10)             # before on_drift), support 1 -> not protected
    _create_at(model, 11)          # id 4, protected
    assert _ids(model) == [0, 1, 2, 4]
    assert _removed(model) == [3]


def test_r1_protection_expires_after_the_grace_period():
    response = ProtectResponse(grace_period=5)
    model = _model_with_rules(response, [5, 2, 9])
    _alarm(model, 10)             # window = (10, 15]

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
    _alarm(model, 10)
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
    _alarm(model, 10)             # window = (10, 15]
    _create_at(model, 12)          # id 3 protected, id 1 deleted
    _alarm(model, 14)             # still open -> window = (10, 19], id 3 stays protected
    assert (response.window_start, response.window_end) == (10, 19)
    _create_at(model, 18)          # id 4 protected too; weakest old rule (id 0) deleted
    assert _ids(model) == [2, 3, 4]

    _alarm(model, 30)             # window was closed -> a new one: (30, 35]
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


# ----------------------------------------------------------------------------------
# R2 - prune stale rules
# ----------------------------------------------------------------------------------

def _events(model, kind):
    return [ev for ev in model.events if ev["event"] == kind]


def _set(model, field, values):
    for rule, value in zip(model.rules, values):
        setattr(rule, field, value)


def test_r2_prunes_only_the_stale_rules():
    model = _model_with_rules(PruneResponse(prune_window=100, grace_period=50), [5, 2, 9, 4])
    # Alarm at t=1000 -> the last 100 samples are 901..1000; stale = last_active_t <= 900.
    _set(model, "last_active_t", [900, 901, 10, 1000])
    _alarm(model, 1000)
    assert _ids(model) == [1, 3]
    pruned = _events(model, "prune")
    assert [ev["rule_id"] for ev in pruned] == [0, 2]
    assert all(ev["t"] == 1000 for ev in pruned)
    # rule_age = t - born_t (rule i was born at step i); rule_support = baseline support.
    assert [(ev["rule_age"], ev["rule_support"]) for ev in pruned] == [(1000, 5), (998, 9)]


def test_r2_always_keeps_at_least_one_rule():
    model = _model_with_rules(PruneResponse(prune_window=100, grace_period=50), [5, 2, 9])
    _set(model, "last_active_t", [10, 300, 200])       # all stale at t=1000
    _alarm(model, 1000)
    assert _ids(model) == [1]                           # the most recently active one stays
    assert len(_events(model, "prune")) == 2


def test_r2_nothing_stale_nothing_pruned():
    model = _model_with_rules(PruneResponse(prune_window=100, grace_period=50), [5, 2, 9])
    _set(model, "last_active_t", [950, 990, 1000])
    _alarm(model, 1000)
    assert _ids(model) == [0, 1, 2]
    assert _events(model, "prune") == []
    assert [ev["event"] for ev in model.events[-1:]] == ["drift_response"]


def test_r2_cap_deletes_the_stalest_rule_during_the_grace_window_only():
    model = _model_with_rules(PruneResponse(prune_window=100, grace_period=50), [5, 2, 9])
    _set(model, "last_active_t", [990, 995, 950])       # none is stale; id 2 is the stalest
    _alarm(model, 1000)                                # grace window = (1000, 1050]

    _create_at(model, 1050)                             # last step of the window
    # Baseline would delete the new rule (support 1). R2 deletes id 2, although it has the
    # HIGHEST support, because it has been inactive for the longest time.
    assert _ids(model) == [0, 1, 3]
    assert _removed(model) == [2]

    _create_at(model, 1051)                             # window closed -> baseline rule:
    assert _ids(model) == [0, 1, 4]                     # first lowest support (id 3) goes
    assert _removed(model) == [2, 3]


def test_r2_invalid_parameters_fail_loudly():
    with pytest.raises(ValueError, match="prune_window"):
        PruneResponse(prune_window=0)
    with pytest.raises(ValueError, match="grace_period"):
        PruneResponse(grace_period=-1)


# ----------------------------------------------------------------------------------
# R3 - recalibrate the rule-creation statistics
# ----------------------------------------------------------------------------------

def _learn(model, points):
    for p in points:
        model.learn_one(np.array(p, dtype=float), 0)


POINTS = [[0.1, 0.2], [0.3, 0.1], [0.9, 0.8], [0.7, 0.9], [0.8, 0.6]]


def test_r3_resets_the_global_statistics_from_the_last_b_samples():
    model = InstrumentedSafe(2, 2, response=RecalibrateResponse(recal_buffer=3), **BASELINE_DEFAULTS)
    _learn(model, POINTS)
    assert model.K == 5                                  # cumulative since sample 1
    rules_before = [(r.rule_id, r.support, r.center.copy()) for r in model.rules]

    model.on_drift(4)

    last3 = np.array(POINTS[-3:])
    # Worked out by hand: mean of the last 3 points and mean of their squared norms.
    assert model.global_mean == pytest.approx([0.8, (0.8 + 0.9 + 0.6) / 3])
    assert model.global_X2 == pytest.approx((0.81 + 0.64 + 0.49 + 0.81 + 0.64 + 0.36) / 3)
    assert np.allclose(model.global_mean, last3.mean(axis=0))
    assert model.K == 3
    assert model.events[-2:] == [
        {"t": 4, "event": "drift_response", "rule_id": -1, "rule_age": -1, "rule_support": -1},
        {"t": 4, "event": "recalibrate", "rule_id": -1, "rule_age": -1, "rule_support": -1},
    ]
    # The rule base itself is not touched by R3.
    assert [(r.rule_id, r.support) for r in model.rules] == [(i, s) for i, s, _ in rules_before]
    for r, (_, _, center) in zip(model.rules, rules_before):
        assert np.array_equal(r.center, center)

    # Learning goes on normally from the new statistics.
    _learn(model, [[0.5, 0.5]])
    assert model.K == 4
    assert model.global_mean == pytest.approx((last3.sum(axis=0) + [0.5, 0.5]) / 4)


def test_r3_uses_what_it_has_when_the_buffer_is_not_full_yet():
    model = InstrumentedSafe(2, 2, response=RecalibrateResponse(recal_buffer=200), **BASELINE_DEFAULTS)
    _learn(model, POINTS[:2])
    model.on_drift(1)
    assert model.K == 2
    assert model.global_mean == pytest.approx([0.2, 0.15])
    assert model.global_X2 == pytest.approx((0.01 + 0.04 + 0.09 + 0.01) / 2)
    assert len(_events(model, "recalibrate")) == 1


def test_r3_with_an_empty_buffer_does_nothing():
    # Through the model, an alarm before any learn_one is now rejected by the clock check
    # (InstrumentedSafe.on_drift), and nothing is changed or logged.
    model = InstrumentedSafe(2, 2, response=RecalibrateResponse(recal_buffer=200), **BASELINE_DEFAULTS)
    with pytest.raises(ValueError, match="on_drift"):
        model.on_drift(0)
    assert model.events == []

    # R3's own guard, called directly with an empty buffer: K must stay as it is (never
    # forced to 0 or to a made-up value), global_mean stays None, no "recalibrate" event.
    model.response.on_drift(model, 0)
    assert model.K == 0 and model.global_mean is None and model.global_X2 == 0.0
    assert model.events == []

    # The model then starts exactly like a fresh one.
    _learn(model, POINTS)
    fresh = InstrumentedSafe(2, 2, **BASELINE_DEFAULTS)
    _learn(fresh, POINTS)
    assert model.K == fresh.K == 5
    assert np.array_equal(model.global_mean, fresh.global_mean)
    assert [r.support for r in model.rules] == [r.support for r in fresh.rules]

    # Same guarantee if the buffer is emptied by hand after some learning: K is not touched.
    model.response.buffer.clear()
    model.on_drift(4)
    assert model.K == 5
    assert _events(model, "recalibrate") == []


def test_r3_buffer_stores_copies_of_the_inputs():
    model = InstrumentedSafe(2, 2, response=RecalibrateResponse(recal_buffer=5), **BASELINE_DEFAULTS)
    x = np.array([0.2, 0.4])
    model.learn_one(x, 0)
    x[:] = 99.0                                          # the caller reuses its array
    model.on_drift(0)
    assert model.global_mean == pytest.approx([0.2, 0.4])


def test_r3_invalid_buffer_size_fails_loudly():
    with pytest.raises(ValueError, match="recal_buffer"):
        RecalibrateResponse(recal_buffer=0)


# ----------------------------------------------------------------------------------
# R4 - partial reset
# ----------------------------------------------------------------------------------

def test_r4_keeps_exactly_the_k_rules_with_highest_decayed_support():
    model = _model_with_rules(PartialResetResponse(reset_keep_k=2), [50, 3, 40, 2, 7])
    # Rule 0 has by far the highest (never-decaying) support but was not winning lately;
    # the recent winners are rules 3 and 1.
    _set(model, "decayed_support", [0.4, 6.0, 0.1, 9.5, 2.0])
    _alarm(model, 100)
    assert model.n_rules_ == 2
    assert _ids(model) == [1, 3]                         # list order is preserved
    removed = _events(model, "reset_remove")
    assert [ev["rule_id"] for ev in removed] == [0, 2, 4]
    assert [(ev["t"], ev["rule_age"], ev["rule_support"]) for ev in removed] == [
        (100, 100, 50), (100, 98, 40), (100, 96, 7),
    ]


def test_r4_tie_keeps_the_rule_that_comes_first():
    model = _model_with_rules(PartialResetResponse(reset_keep_k=1), [1, 1, 1])
    _set(model, "decayed_support", [2.0, 2.0, 2.0])
    _alarm(model, 10)
    assert _ids(model) == [0]


@pytest.mark.parametrize("n_rules", [1, 2])
def test_r4_does_nothing_with_k_or_fewer_rules(n_rules):
    model = _model_with_rules(PartialResetResponse(reset_keep_k=2), [4] * n_rules)
    _alarm(model, 10)
    assert model.n_rules_ == n_rules
    assert _events(model, "reset_remove") == []


def test_r4_invalid_k_fails_loudly():
    with pytest.raises(ValueError, match="reset_keep_k"):
        PartialResetResponse(reset_keep_k=0)


# ----------------------------------------------------------------------------------
# R2, R3, R4 end to end
# ----------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "make_response, own_event",
    [
        (lambda: PruneResponse(prune_window=100, grace_period=100), "prune"),
        (lambda: RecalibrateResponse(recal_buffer=100), "recalibrate"),
        (lambda: PartialResetResponse(reset_keep_k=2), "reset_remove"),
    ],
)
def test_responses_run_on_a_stream_and_keep_the_event_log_consistent(make_response, own_event):
    from src.contracts import EVENT_COLUMNS, EVENT_TYPES
    from tests.test_proposed_instrumented import _sea_with_drift

    n, alarms = 2000, (1050, 1500)
    X, y, n_classes = _sea_with_drift(n)
    model = InstrumentedSafe(X.shape[1], n_classes, response=make_response(), **BASELINE_DEFAULTS)
    r0 = InstrumentedSafe(X.shape[1], n_classes, response=NoResponse(), **BASELINE_DEFAULTS)
    for t in range(n):
        p, p0 = model.predict_one(X[t]), r0.predict_one(X[t])
        assert p in range(n_classes)
        if t <= alarms[0]:
            assert p == p0, f"differs from R0 before the first alarm, at t={t}"
        model.learn_one(X[t], int(y[t]))
        r0.learn_one(X[t], int(y[t]))
        if t in alarms:
            model.on_drift(t)
        assert 1 <= model.n_rules_ <= BASELINE_DEFAULTS["max_rules"]

    counts = {}
    for ev in model.events:
        assert list(ev.keys()) == EVENT_COLUMNS and ev["event"] in EVENT_TYPES
        counts[ev["event"]] = counts.get(ev["event"], 0) + 1
    assert counts["drift_response"] == len(alarms)
    assert counts.get(own_event, 0) > 0
    # The log explains the size of the rule base: created minus every kind of removal.
    removed = sum(counts.get(k, 0) for k in ("remove_cap", "merge", "prune", "reset_remove"))
    assert model.n_rules_ == counts["create"] - removed
