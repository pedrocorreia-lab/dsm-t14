"""InstrumentedSafe with R0 must be the baseline plus bookkeeping, and nothing else."""

from collections import Counter

import numpy as np
import pytest
from river.datasets import synth

from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.contracts import EVENT_COLUMNS, EVENT_TYPES, StreamModel
from src.proposed.adapters import BASELINE_DEFAULTS
from src.proposed.instrumented import NO_RULE, InstrumentedSafe
from src.proposed.responses import NoResponse

N_SAMPLES = 3000


def _take(stream, n: int):
    """First n samples of a river stream as lists (features in sorted key order)."""
    X, y = [], []
    for x_dict, label in stream.take(n):
        X.append([x_dict[k] for k in sorted(x_dict)])
        y.append(int(label))
    return X, y


def _scale(X, y):
    """Min-max scale to [0, 1] over the whole stream, like the upstream script."""
    X = np.asarray(X, dtype=float)
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    return X, np.asarray(y, dtype=int)


def _sea_with_drift(n: int):
    # Real, abrupt concept change in the middle: SEA variant 0 -> variant 2 (different
    # threshold). Built by concatenation because river 0.26.1's ConceptDriftStream raises
    # OverflowError with width=1 when the drift position is more than ~177 samples away.
    X_a, y_a = _take(synth.SEA(variant=0, seed=11), n // 2)
    X_b, y_b = _take(synth.SEA(variant=2, seed=12), n - n // 2)
    X, y = _scale(X_a + X_b, y_a + y_b)
    return X, y, 2


def _random_rbf(n: int):
    stream = synth.RandomRBF(
        seed_model=21, seed_sample=22, n_classes=3, n_features=5, n_centroids=10
    )
    X, y = _scale(*_take(stream, n))
    return X, y, 3


STREAMS = {"sea_drift": _sea_with_drift, "random_rbf": _random_rbf}


def _assert_same_state(model: InstrumentedSafe, original: EvolvingNeuroFuzzyUnimSafe):
    """Bit-for-bit equality of everything the baseline's maths depends on."""
    assert model.K == original.K
    assert model.global_X2 == original.global_X2
    assert np.array_equal(model.global_mean, original.global_mean)
    assert np.array_equal(model.current_feature_weights, original.current_feature_weights)
    assert len(model.rules) == len(original.rules)
    for r_m, r_o in zip(model.rules, original.rules):
        assert r_m.support == r_o.support
        assert r_m.sigma == r_o.sigma
        assert np.array_equal(r_m.center, r_o.center)
        assert np.array_equal(r_m.w, r_o.w)
        assert np.array_equal(r_m.class_counts, r_o.class_counts)


def _run_side_by_side(X, y, n_classes, model_kwargs, alarm_every=500):
    """Prequential run of R0 and of the original class on the same samples.

    on_drift is called on R0 every `alarm_every` steps: for R0 an alarm must change nothing.
    Returns the R0 model and its predictions; asserts equality at every step.
    """
    n_features = X.shape[1]
    model = InstrumentedSafe(n_features, n_classes, response=NoResponse(), **model_kwargs)
    original = EvolvingNeuroFuzzyUnimSafe(
        n_features=n_features, n_classes=n_classes, **model_kwargs
    )
    preds = []
    n_removed = 0  # events that take a rule out of the rule base, counted incrementally
    n_created = 0
    seen = 0
    for t in range(len(y)):
        # Test-then-train on both models.
        y_hat = model.predict_one(X[t])
        assert y_hat == int(original.predict(X[t : t + 1])[0]), f"prediction differs at t={t}"
        model.learn_one(X[t], int(y[t]))
        original.partial_fit(X[t : t + 1], y[t : t + 1])
        if t % alarm_every == alarm_every - 1:
            model.on_drift(t)
        assert model.n_rules_ == original.n_rules_, f"n_rules_ differs at t={t}"

        # Event accounting: the log must explain the size of the rule base at every step.
        for ev in model.events[seen:]:
            n_created += ev["event"] == "create"
            n_removed += ev["event"] in ("remove_cap", "merge")
        seen = len(model.events)
        assert model.n_rules_ == n_created - n_removed, f"event accounting broken at t={t}"
        preds.append(y_hat)

    _assert_same_state(model, original)
    return model, np.asarray(preds)


@pytest.mark.parametrize("stream_name", sorted(STREAMS))
def test_r0_equals_baseline_step_by_step(stream_name):
    X, y, n_classes = STREAMS[stream_name](N_SAMPLES)
    model, preds = _run_side_by_side(X, y, n_classes, dict(BASELINE_DEFAULTS))

    # Sanity: the comparison is not trivial.
    assert len(set(preds.tolist())) > 1
    assert model.n_rules_ > 1
    counts = Counter(ev["event"] for ev in model.events)
    assert counts["create"] > 5
    assert counts["remove_cap"] > 0          # the cap was actually hit
    assert counts["drift_response"] == N_SAMPLES // 500
    # With max_rules=5 the baseline cannot merge (CLAUDE.md section 2 / module docstring).
    assert counts["merge"] == 0


def test_r0_equals_baseline_when_merging_is_possible():
    # Not our experimental configuration: parameters chosen only so that the merge branch
    # of the baseline really runs, to check that it is logged and still equivalent.
    X, y, n_classes = _sea_with_drift(1500)
    kwargs = dict(max_rules=None, tau_merge=0.3, min_rules_for_merge=1, min_support_for_merge=1)
    model, _ = _run_side_by_side(X, y, n_classes, kwargs)
    counts = Counter(ev["event"] for ev in model.events)
    assert counts["merge"] > 0
    assert counts["remove_cap"] == 0


def test_merge_is_not_counted_as_an_activation():
    # Review of PR #1: a merge raises the support of the older rule, which must not be read
    # as that rule winning. Merges only happen on creation steps (no winner on those steps),
    # so after a merge at step t no remaining rule may have last_active_t == t.
    # With support_decay = 1, decayed_support must still equal the baseline's support.
    X, y, n_classes = _sea_with_drift(1500)
    model = InstrumentedSafe(
        n_features=X.shape[1], n_classes=n_classes, support_decay=1.0,
        max_rules=None, tau_merge=0.3, min_rules_for_merge=1, min_support_for_merge=1,
    )
    n_merges = 0
    for t, (xi, yi) in enumerate(zip(X, y)):
        n_events = len(model.events)
        model.learn_one(xi, int(yi))
        merged = any(ev["event"] == "merge" for ev in model.events[n_events:])
        if merged:
            n_merges += 1
            assert all(r.last_active_t < t for r in model.rules), f"merge target activated at t={t}"
        for r in model.rules:
            assert r.decayed_support == pytest.approx(r.support), f"t={t}, rule {r.rule_id}"
    assert n_merges > 0


def test_events_follow_the_contract():
    X, y, n_classes = _sea_with_drift(N_SAMPLES)
    model, _ = _run_side_by_side(X, y, n_classes, dict(BASELINE_DEFAULTS))

    created_ids = []
    for ev in model.events:
        assert list(ev.keys()) == EVENT_COLUMNS
        assert ev["event"] in EVENT_TYPES
        for col in ("t", "rule_id", "rule_age", "rule_support"):
            assert isinstance(ev[col], int)
        if ev["event"] == "drift_response":
            assert (ev["rule_id"], ev["rule_age"], ev["rule_support"]) == (NO_RULE,) * 3
        else:
            assert ev["rule_id"] >= 0 and ev["rule_age"] >= 0 and ev["rule_support"] >= 1
        if ev["event"] == "create":
            created_ids.append(ev["rule_id"])
            assert ev["rule_age"] == 0 and ev["rule_support"] == 1

    # Events are appended in time order, and rule ids are unique and never reused.
    ts = [ev["t"] for ev in model.events]
    assert ts == sorted(ts)
    assert created_ids == list(range(len(created_ids)))
    # Every removed rule was created before, and is removed only once.
    removed_ids = [ev["rule_id"] for ev in model.events if ev["event"] == "remove_cap"]
    assert len(removed_ids) == len(set(removed_ids))
    assert set(removed_ids) <= set(created_ids)
    # The rules still alive are exactly the created ones that were not removed.
    assert sorted(r.rule_id for r in model.rules) == sorted(set(created_ids) - set(removed_ids))


def test_rule_bookkeeping_invariants():
    X, y, n_classes = _random_rbf(N_SAMPLES)
    model, _ = _run_side_by_side(X, y, n_classes, dict(BASELINE_DEFAULTS))
    last_t = N_SAMPLES - 1
    for r in model.rules:
        assert 0 <= r.born_t <= r.last_active_t <= last_t
        # decayed_support counts the same activations as support, but with forgetting.
        assert 0.0 < r.decayed_support <= r.support


def test_bookkeeping_on_a_hand_made_case():
    """Three samples whose effect on the baseline can be worked out by hand."""
    model = InstrumentedSafe(2, 2, max_rules=1, support_decay=0.5)
    assert isinstance(model, StreamModel)
    assert model.n_rules_ == 0 and model.events == []

    # t=0: the first sample always creates a rule.
    model.learn_one(np.array([0.5, 0.5]), 0)
    (r0,) = model.rules
    assert (r0.rule_id, r0.born_t, r0.last_active_t, r0.support) == (0, 0, 0, 1)
    assert r0.decayed_support == 1.0

    # t=1: the same point again -> distance 0 to rule 0, which wins (support 1 -> 2).
    model.learn_one(np.array([0.5, 0.5]), 0)
    assert model.n_rules_ == 1
    assert (r0.support, r0.last_active_t) == (2, 1)
    assert r0.decayed_support == pytest.approx(0.5 * 1.0 + 1.0)

    # t=2: a point farther from the global mean than any centre -> a new rule (id 1) is
    # created; the cap (max_rules=1) deletes the lowest support, i.e. that new rule at age 0.
    model.learn_one(np.array([0.9, 0.1]), 1)
    assert [r.rule_id for r in model.rules] == [0]
    assert (r0.support, r0.last_active_t) == (2, 1)           # rule 0 did not win at t=2
    assert r0.decayed_support == pytest.approx(0.5 * 1.5)     # only decayed

    assert model.events == [
        {"t": 0, "event": "create", "rule_id": 0, "rule_age": 0, "rule_support": 1},
        {"t": 2, "event": "create", "rule_id": 1, "rule_age": 0, "rule_support": 1},
        {"t": 2, "event": "remove_cap", "rule_id": 1, "rule_age": 0, "rule_support": 1},
    ]

    # R0: an alarm is logged and nothing else happens.
    model.on_drift(2)
    assert model.events[-1] == {
        "t": 2, "event": "drift_response", "rule_id": NO_RULE, "rule_age": NO_RULE,
        "rule_support": NO_RULE,
    }
    assert [r.rule_id for r in model.rules] == [0]


def test_predict_one_does_not_change_the_model():
    X, y, n_classes = _sea_with_drift(300)
    model = InstrumentedSafe(X.shape[1], n_classes, **BASELINE_DEFAULTS)
    for t in range(200):
        model.learn_one(X[t], int(y[t]))
    n_events = len(model.events)
    snapshot = [(r.rule_id, r.support, r.decayed_support, r.last_active_t, r.center.copy(),
                 r.class_counts.copy()) for r in model.rules]
    for t in range(200, 300):
        model.predict_one(X[t])
    assert len(model.events) == n_events and model._t == 199
    for r, (rid, sup, dsup, last, center, counts) in zip(model.rules, snapshot):
        assert (r.rule_id, r.support, r.decayed_support, r.last_active_t) == (rid, sup, dsup, last)
        assert np.array_equal(r.center, center) and np.array_equal(r.class_counts, counts)


def test_on_drift_fails_loudly_on_a_clock_mismatch():
    model = InstrumentedSafe(2, 2, **BASELINE_DEFAULTS)
    # Alarm before any sample was learned.
    with pytest.raises(ValueError, match="on_drift"):
        model.on_drift(0)
    for x in ([0.1, 0.2], [0.8, 0.9], [0.4, 0.5]):
        model.learn_one(np.array(x), 0)
    assert model._t == 2
    n_events, n_rules = len(model.events), model.n_rules_
    for bad in (model._t + 1, model._t - 1):     # e.g. a 1-based runner, or a stale t
        with pytest.raises(ValueError, match="0-based index"):
            model.on_drift(bad)
    # A rejected call changes nothing and logs nothing.
    assert len(model.events) == n_events and model.n_rules_ == n_rules
    # The right t is accepted.
    model.on_drift(model._t)
    assert model.events[-1]["event"] == "drift_response" and model.events[-1]["t"] == 2


def test_invalid_support_decay_fails_loudly():
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="support_decay"):
            InstrumentedSafe(2, 2, support_decay=bad)


def test_unknown_event_type_fails_loudly():
    model = InstrumentedSafe(2, 2)
    with pytest.raises(ValueError, match="Unknown event"):
        model._log(0, "explode")
