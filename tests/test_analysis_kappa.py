"""Kappa-based drop / recovery, learning before the drift, structure after the drift and
whole-stream metrics from the warm-up on (frozen protocol, docs/DECISIONS.md 2026-12-01).

Hand-computed values. Key fact used throughout: with y_t = t % 2 every window of even length
has P(y=0) = P(y=1) = 1/2, so p_e = 1/2 and kappa = 2 * accuracy - 1 exactly.
"""

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import metrics as m
from tests.fixtures import make_fake_runs as fk


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d, seeds=(1,))
    return d / "runs"


@pytest.fixture(scope="module")
def proto(tmp_path_factory):
    d = tmp_path_factory.mktemp("proto_results")
    fk.make_protocol_results(d)
    return d


def _run(folder, stream, variant, trigger, seed=1):
    return m.load_run(folder / fk.run_id_of(stream, seed, variant, trigger))


# ----------------------------------------------------------------------------------------------
# kappa_drift_recovery on tiny hand-made streams (W = 4)
# ----------------------------------------------------------------------------------------------
def _small(y_hat_after, wrong_until=None, n=40, d=20):
    """y = t % 2; y_hat = y before d; from d on: y (ok), 1-y (wrong) until ``wrong_until``."""
    t = np.arange(n)
    y = t % 2
    y_hat = y.copy()
    if y_hat_after == "wrong":
        stop = n if wrong_until is None else wrong_until
        y_hat[d:stop] = 1 - y[d:stop]
    return y, y_hat


def test_kappa_recovery_small_example():
    # Wrong in [20, 28). L = kappa over [16, 19] = 1. Windows ending at 23..27 are all wrong:
    # kappa -1, first minimum at t=23, drop 2. Threshold 0.9 needs accuracy >= 0.95, i.e. a
    # window fully after 28: first t = 31 -> recovery 11.
    y, y_hat = _small("wrong", wrong_until=28)
    row = m.kappa_drift_recovery(y, y_hat, [20], W=4, H=20, learn_len=10, post_len=12).iloc[0]
    assert row["k_pre_level"] == pytest.approx(1.0)
    assert row["k_t_min"] == 23 and row["k_min"] == pytest.approx(-1.0)
    assert row["k_drop"] == pytest.approx(2.0)
    assert row["k_recovery_time"] == 11
    assert not row["k_censored"] and not row["k_no_drop"] and not row["k_not_learned"]
    assert row["kappa_learn_before"] == pytest.approx(1.0)        # [10, 20): all correct
    # [20, 32): 8 wrong, 4 correct -> accuracy 1/3 -> kappa 2/3 - 1.
    assert row["kappa_post"] == pytest.approx(-1 / 3)


def test_kappa_recovery_censored_and_cut_at_next_drift():
    y, y_hat = _small("wrong")                                   # never right again
    row = m.kappa_drift_recovery(y, y_hat, [20], W=4, H=20).iloc[0]
    assert row["k_censored"] and row["k_recovery_time"] == 40 - 20
    # A second drift at 30 ends the study of the first one: censored at 30 - 20.
    rows = m.kappa_drift_recovery(y, y_hat, [20, 30], W=4, H=20)
    assert rows.loc[0, "k_censored"] and rows.loc[0, "k_recovery_time"] == 10


def test_kappa_no_drop_is_zero():
    y, y_hat = _small("ok")
    row = m.kappa_drift_recovery(y, y_hat, [20], W=4, H=20).iloc[0]
    assert row["k_no_drop"] and row["k_recovery_time"] == 0 and row["k_drop"] == 0


def test_kappa_not_learned_gives_nan_never_zero():
    # Predicting always class 0 on balanced labels: kappa 0 before the drift -> not learned.
    t = np.arange(40)
    row = m.kappa_drift_recovery(t % 2, np.zeros(40, int), [20], W=4, H=20).iloc[0]
    assert row["k_pre_level"] == 0 and row["k_not_learned"]
    assert math.isnan(row["k_drop"]) and math.isnan(row["k_recovery_time"])
    # One class only in the window: kappa undefined (p_e = 1) -> also "not learned".
    row = m.kappa_drift_recovery(np.zeros(40, int), np.zeros(40, int), [20], W=4).iloc[0]
    assert math.isnan(row["k_pre_level"]) and row["k_not_learned"]


def test_kappa_too_early_and_no_drift():
    y, y_hat = _small("wrong")
    row = m.kappa_drift_recovery(y, y_hat, [2], W=4, H=20, learn_len=10).iloc[0]
    assert math.isnan(row["k_pre_level"]) and math.isnan(row["kappa_learn_before"])
    assert not row["k_not_learned"]                  # unknown, not "not learned"
    empty = m.kappa_drift_recovery(y, y_hat, [], W=4)
    assert len(empty) == 0 and list(empty.columns) == m.KAPPA_DRIFT_COLUMNS


# ----------------------------------------------------------------------------------------------
# On the fake runs: kappa = 2 * accuracy - 1, so the kappa results follow from the accuracy ones
# ----------------------------------------------------------------------------------------------
def test_windowed_kappa_is_two_acc_minus_one_on_fake_runs(fake):
    r = _run(fake, "sea_abrupt", "R1", "adwin")
    acc = m.windowed_accuracy(r.correct)
    kap = m.windowed_kappa(r.y, r.y_hat)
    ok = ~np.isnan(acc)
    assert np.allclose(kap[ok], 2 * acc[ok] - 1)


@pytest.mark.parametrize("variant", ["R0", "R1", "R2", "R3", "R4"])
def test_kappa_recovery_equals_accuracy_recovery_with_equivalent_threshold(fake, variant):
    # L_acc = 0.9 -> L = 0.8; kappa >= 0.9 * 0.8 = 0.72  <=>  accuracy >= 0.86 = (0.86/0.9) * 0.9.
    r = _run(fake, "sea_abrupt", variant, "adwin")
    k = m.kappa_drift_recovery(r.y, r.y_hat, r.drift_points).iloc[0]
    a = m.drift_recovery(r.correct, r.drift_points, recovery_frac=0.86 / 0.9).iloc[0]
    assert k["k_pre_level"] == pytest.approx(0.8)
    assert k["k_drop"] == pytest.approx(2 * a["drop"])
    assert k["k_t_min"] == a["t_min"]
    assert k["k_recovery_time"] == a["recovery_time"]


def test_kappa_censored_on_edge_never(fake):
    r = _run(fake, "edge_never", "R0", "adwin")
    row = m.kappa_drift_recovery(r.y, r.y_hat, r.drift_points).iloc[0]
    assert row["k_censored"] and row["k_recovery_time"] == 3000


def test_learn_before_and_post_drift_kappa(proto):
    # R1/adwin: accuracy 0.8 in [1001, 3000) after its false alarm -> kappa over [2000, 3000)
    # is 0.6. After the drift: [3000, 3400) at 0.5 (200 correct) + [3400, 5000) at 0.9 (1440
    # correct) -> accuracy 0.82 -> kappa 0.64.
    r = _run(proto / "runs", fk.PROTO_STREAM, "R1", "adwin")
    row = m.kappa_drift_recovery(r.y, r.y_hat, r.drift_points).iloc[0]
    assert row["kappa_learn_before"] == pytest.approx(0.6)
    assert row["kappa_post"] == pytest.approx(0.64)
    # R1/oracle: 0.9 before (as R0); [3000, 3300) 150 correct + [3300, 5000) 1530 -> 0.84 -> 0.68.
    r = _run(proto / "runs", fk.PROTO_STREAM, "R1", "oracle")
    row = m.kappa_drift_recovery(r.y, r.y_hat, r.drift_points).iloc[0]
    assert row["kappa_learn_before"] == pytest.approx(0.8)
    assert row["kappa_post"] == pytest.approx(0.68)


# ----------------------------------------------------------------------------------------------
# Structure after the drift
# ----------------------------------------------------------------------------------------------
def test_rule_lifetimes_known_values(fake):
    life = m.rule_lifetimes(_run(fake, "sea_abrupt", "R1", "adwin").events, fk.N_ABRUPT)
    got = {int(r.rule_id): (int(r.t_create), r.lifetime, bool(r.censored))
           for r in life.itertuples()}
    assert got == {0: (0, 3060, False), 1: (5, 5995, True), 2: (20, 5980, True),
                   3: (2800, 0, False), 10: (3060, 2940, True), 11: (3100, 300, False)}


def test_event_metrics_are_fast_on_a_real_sized_run():
    # Real runs: n = 10 000 and a rule created (and deleted by the cap) on ~90 % of samples,
    # i.e. ~18 000 events, 1053 runs. The old rule_survival took ~1 s per run; now ~0.02 s.
    import time
    n, rows = 10_000, []
    for t in range(n):
        if t % 10:
            rows += [(t, "create", t, 0, 1), (t, "remove_cap", t, 0, 1)]
    ev = pd.DataFrame(rows, columns=m.EVENT_COLUMNS)
    start = time.perf_counter()
    surv = m.rule_survival(ev, list(range(500, n, 1000)), n)
    m.drift_structure(ev, [5000], n)
    assert time.perf_counter() - start < 0.5
    assert len(surv) == 10 * 450 and (surv["lifetime"] == 0).all()


@pytest.mark.parametrize("variant, expected", [
    # created, removed in [3000, 4000), share of new rules removed in their step, alive >= 100
    ("R0", (2, 2, 1.0, 0.0)),     # rules 10, 11 deleted by the cap at once (H1)
    ("R1", (2, 2, 0.0, 1.0)),     # old rule 0 removed at 3060, rule 11 after 300 samples
    ("R2", (1, 1, 0.0, 1.0)),     # prune at 3050, rule 10 kept
])
def test_drift_structure_known_values(fake, variant, expected):
    r = _run(fake, "sea_abrupt", variant, "adwin")
    row = m.drift_structure(r.events, r.drift_points, r.n).iloc[0]
    assert (row["created_after_drift"], row["removed_after_drift"],
            row["frac_new_removed_same_step"], row["frac_new_alive_100"]) == expected


def test_drift_structure_baseline_is_nan(fake):
    r = _run(fake, "sea_abrupt", "baseline", "none")
    t = m.drift_table(r)
    assert t[["created_after_drift", "frac_new_alive_100"]].isna().all().all()


def test_oracle_response_removal_at_d_is_counted(proto):
    r = _run(proto / "runs", fk.PROTO_STREAM, "R2", "oracle")
    row = m.drift_structure(r.events, r.drift_points, r.n).iloc[0]
    assert row["removed_after_drift"] == 1 and row["created_after_drift"] == 1


# ----------------------------------------------------------------------------------------------
# Run summary: warm-up, max_rules, kappa columns
# ----------------------------------------------------------------------------------------------
def test_whole_stream_metrics_start_after_the_warmup(proto, fake):
    r = _run(proto / "runs", fk.PROTO_STREAM, "R0", "adwin")
    s = m.run_summary(r)
    # [500, 3000) at 0.9 -> 2250 correct; [3000, 6000) at 0.5 -> 1500 correct.
    assert s["eval_start"] == 500 and s["scaling"] == "warmup"
    assert s["accuracy"] == pytest.approx(3750 / 5500)
    assert s["kappa"] == pytest.approx(2 * 3750 / 5500 - 1)
    g = m.run_summary(_run(fake, "sea_abrupt", "R0", "adwin"))
    assert g["eval_start"] == 0 and g["scaling"] == "global"


def test_warmup_n_from_config_is_used(proto, tmp_path):
    import shutil
    src = proto / "runs" / fk.run_id_of(fk.PROTO_STREAM, 1, "R0", "adwin")
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    cfg = json.loads((dst / "config.json").read_text())
    cfg["stream_params"] = {"warmup_n": 1000}
    (dst / "config.json").write_text(json.dumps(cfg))
    assert m.load_run(dst).eval_start == 1000


def test_missing_scaling_fails_loudly(fake, tmp_path):
    import shutil
    src = fake / fk.run_id_of("sea_abrupt", 1, "R0", "adwin")
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    cfg = json.loads((dst / "config.json").read_text())
    del cfg["scaling"]
    (dst / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(KeyError, match="scaling"):
        m.run_summary(m.load_run(dst))


def test_max_rules_from_model_params(proto):
    assert _run(proto / "runs_maxrules10", fk.PROTO_STREAM, "R0", "adwin").max_rules == 10
    assert _run(proto / "runs", fk.PROTO_STREAM, "R0", "adwin").max_rules == 5   # default


def test_run_summary_kappa_columns(proto):
    s = m.run_summary(_run(proto / "runs", fk.PROTO_STREAM, "R1", "oracle"))
    assert s["mean_k_pre_level"] == pytest.approx(0.8)
    assert s["mean_kappa_post"] == pytest.approx(0.68)
    assert s["n_not_learned"] == 0 and s["n_k_censored"] == 0
    assert s["mean_created_after_drift"] == 1 and s["mean_frac_new_alive_100"] == 1.0
    never = m.run_summary(_run(proto / "runs", fk.PROTO_STREAM, "R0", "adwin"))
    assert never["n_k_censored"] == 1 and never["mean_k_recovery_time"] == 3000


def test_run_summary_not_learned_is_counted_not_averaged(proto):
    s = m.run_summary(_run(proto / "runs", "flat_abrupt", "R0", "adwin"))
    assert s["n_not_learned"] == 1
    assert math.isnan(s["mean_k_drop"]) and math.isnan(s["mean_k_recovery_time"])
    assert s["mean_k_pre_level"] == 0


def test_drift_metrics_have_both_versions(fake):
    t = m.drift_table(_run(fake, "sea_abrupt", "R0", "adwin"))
    for col in m.DRIFT_COLUMNS + m.KAPPA_DRIFT_COLUMNS + m.DRIFT_STRUCTURE_COLUMNS:
        assert col in t.columns
    assert isinstance(t, pd.DataFrame) and len(t) == 1
