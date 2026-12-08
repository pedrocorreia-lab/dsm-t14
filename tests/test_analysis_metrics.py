"""Metrics are checked against values worked out by hand on the fake runs
(tests/fixtures/make_fake_runs.py). Defaults: W=500, H=2000, Hc=500, threshold 95%."""

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest

from src.analysis import metrics as m
from tests.fixtures import make_fake_runs as fk


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d)
    return d / "runs"


def load(runs_dir, stream, variant, seed=1):
    trigger = "none" if variant == "baseline" else "adwin"
    return m.load_run(runs_dir / fk.run_id_of(stream, seed, variant, trigger))


# ----------------------------------------------------------------------------------------------
# Sliding window
# ----------------------------------------------------------------------------------------------
def test_windowed_accuracy_small_example():
    acc = m.windowed_accuracy(np.array([1, 0, 1, 1, 0]), W=2)
    assert math.isnan(acc[0])                       # window does not fit yet
    assert acc[1:].tolist() == [0.5, 0.5, 1.0, 0.5]


def test_windowed_accuracy_stream_shorter_than_window_is_all_nan():
    assert np.isnan(m.windowed_accuracy(np.ones(10), W=500)).all()


def test_windowed_accuracy_on_fake_run(runs_dir):
    acc = m.windowed_accuracy(load(runs_dir, "sea_abrupt", "R0").correct)
    assert np.isnan(acc[:499]).all() and acc[499] == 0.9
    assert acc[2999] == 0.9
    assert acc[3499] == 0.5 and acc[3799] == 0.5    # windows entirely inside the 0.5 phase
    assert acc[5999] == 0.9


def test_windowed_kappa_known_values(runs_dir):
    ps = load(runs_dir, "sea_abrupt", "R0").per_sample
    kappa = m.windowed_kappa(ps["y"].to_numpy(), ps["y_hat"].to_numpy())
    # 0.9 phase: classes are 50/50, predictions are 60/40 (every error predicts class 0), so
    # p_e = 0.5*0.6 + 0.5*0.4 = 0.5 and kappa = (0.9 - 0.5) / (1 - 0.5) = 0.8.
    assert kappa[2999] == pytest.approx(0.8)
    # 0.5 phase: the model always predicts class 0 -> no better than chance -> kappa = 0.
    assert kappa[3600] == pytest.approx(0.0)
    assert math.isnan(kappa[498])


def test_kappa_is_nan_when_only_one_class_in_window():
    zeros = np.zeros(10, dtype=int)
    assert np.isnan(m.windowed_kappa(zeros, zeros, W=5)[4:]).all()
    assert math.isnan(m.cohen_kappa(zeros, zeros))


def test_cohen_kappa_whole_run():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    y_hat = y.copy()
    y_hat[9] = 0                                     # one error: accuracy 0.9, kappa 0.8
    assert m.cohen_kappa(y, y_hat) == pytest.approx(0.8)


# ----------------------------------------------------------------------------------------------
# Drop and recovery
# ----------------------------------------------------------------------------------------------
def test_drop_and_recovery_known_values(runs_dir):
    # 0.9, drops to 0.5 at d=3000, true accuracy back to 0.9 from t=3800.
    row = m.drift_recovery(load(runs_dir, "sea_abrupt", "R0").correct, [3000]).iloc[0]
    assert row["pre_level"] == 0.9
    assert row["min_acc"] == 0.5
    # First window with only 250 correct: [2998, 3497] = 1 correct pre-drift sample (2998;
    # 2999 is an error of the 0.9 pattern) + 249 even indices among 3000..3497.
    assert row["t_min"] == 3497
    assert row["drop"] == pytest.approx(0.4)
    # Threshold 0.95*0.9 = 0.855 -> at least 428 correct out of 500. A window ending at
    # t = 3799+k holds k recovered samples (k - k//10 correct) and 500-k samples of the 0.5
    # phase. k=443: 399 + 28 = 427 (not enough); k=444: 400 + 28 = 428. So t_rec = 4243.
    assert row["recovery_time"] == 1243
    assert not row["censored"] and not row["no_drop"]
    assert not row["too_early"] and not row["truncated"]


def test_faster_variant_recovers_earlier(runs_dir):
    r0 = m.drift_recovery(load(runs_dir, "sea_abrupt", "R0").correct, [3000]).iloc[0]
    r1 = m.drift_recovery(load(runs_dir, "sea_abrupt", "R1").correct, [3000]).iloc[0]
    # R1 stays at 0.5 for 400 samples instead of 800: same window lag, 400 samples earlier.
    assert r1["recovery_time"] == r0["recovery_time"] - 400
    # ... and its window never becomes fully "bad": 400 bad + 100 good samples at the worst.
    assert r1["min_acc"] == pytest.approx((200 + 90) / 500)


def test_recovery_that_never_happens_is_censored(runs_dir):
    row = m.drift_recovery(load(runs_dir, "edge_never", "R0").correct, [3000]).iloc[0]
    assert row["censored"]
    assert row["recovery_time"] == 3000   # observed length: from d=3000 to the end (n=6000)
    assert row["drop"] == pytest.approx(0.4)


def test_drift_before_first_full_window_is_flagged_not_estimated(runs_dir):
    row = m.drift_recovery(load(runs_dir, "edge_early", "R0").correct, [200]).iloc[0]
    assert row["too_early"]
    for col in ("pre_level", "drop", "recovery_time", "min_acc"):
        assert math.isnan(row[col])
    assert math.isnan(m.pre_drift_level(np.ones(1000), d=499))
    assert m.pre_drift_level(np.ones(1000), d=500) == 1.0


def test_stream_without_drift_gives_empty_table(runs_dir):
    table = m.drift_recovery(load(runs_dir, "sea_none", "R0").correct, [])
    assert len(table) == 0 and list(table.columns) == m.DRIFT_COLUMNS


def test_two_drifts_each_one_stops_at_the_next(runs_dir):
    # Falls to 0.5 at 2000 and stays there; second drift at 4000.
    table = m.drift_recovery(load(runs_dir, "edge_recurring", "R0").correct, [2000, 4000])
    first, second = table.iloc[0], table.iloc[1]
    assert first["censored"] and first["recovery_time"] == 2000    # cut at the next drift
    # Second drift: the level before it is already 0.5 and it does not fall further.
    assert second["pre_level"] == 0.5
    assert second["no_drop"] and second["recovery_time"] == 0 and second["drop"] == 0


def test_horizon_cut_by_end_of_stream_is_flagged():
    correct = fk.build_correct(4000, [(0, 0.9), (3000, 0.5)])
    row = m.drift_recovery(correct, [3000], H=2000).iloc[0]
    assert row["truncated"] and row["censored"] and row["recovery_time"] == 1000


def test_drift_point_outside_stream_fails():
    with pytest.raises(ValueError):
        m.drift_recovery(np.ones(1000), [1000])


# ----------------------------------------------------------------------------------------------
# Structure
# ----------------------------------------------------------------------------------------------
def test_created_removed_per_window(runs_dir):
    run = load(runs_dir, "sea_abrupt", "R0")
    counts = m.structural_counts_per_window(run.events, run.n).set_index("window_start")
    assert len(counts) == 12
    assert counts.loc[0, ["created", "removed"]].tolist() == [3, 0]      # rules 0, 1, 2
    assert counts.loc[2500, ["created", "removed"]].tolist() == [1, 1]   # create + merge at 2800
    assert counts.loc[3000, ["created", "removed"]].tolist() == [2, 2]   # rules 10, 11 in and out
    assert counts["created"].sum() == 6 and counts["removed"].sum() == 3


def test_last_window_may_be_shorter():
    events = pd.DataFrame([fk.ev(1200, "create", 0, 0, 1)])
    counts = m.structural_counts_per_window(events, n=1250, W=500)
    assert counts["window_len"].tolist() == [500, 500, 250]
    assert counts["created"].tolist() == [0, 0, 1]


@pytest.mark.parametrize("variant, after, before, net", [
    ("R0", 4, 2, 0),    # 2 creates + 2 cap removals; control window has create + merge at 2800
    ("R1", 4, 2, 0),    # creates at 3060, 3100; removals at 3060, 3400
    ("R2", 2, 2, 0),    # prune AT the alarm step counts; create at 3200
    ("R3", 2, 2, 2),    # two creates; "recalibrate" is not churn; rule base grows by 2
    ("R4", 4, 2, 0),    # two reset removals at the alarm step + two creates
])
def test_churn_after_true_alarm(runs_dir, variant, after, before, net):
    run = load(runs_dir, "sea_abrupt", variant)
    churn = m.alarm_churn(run.events, run.n_rules, run.alarm_ts).set_index("alarm")
    assert churn.loc[3050, "churn_after"] == after
    assert churn.loc[3050, "churn_before"] == before
    assert churn.loc[3050, "net_rule_change"] == net
    # The false alarm at t=1000 is followed (and preceded) by no structural change at all.
    assert churn.loc[1000, ["churn_after", "churn_before", "net_rule_change"]].tolist() == [0, 0, 0]


def test_churn_edge_cases():
    n_rules = np.full(1000, 3)
    events = pd.DataFrame([fk.ev(0, "create", 0, 0, 1)])
    churn = m.alarm_churn(events, n_rules, [100, 900], Hc=500).set_index("alarm")
    assert math.isnan(churn.loc[100, "churn_before"])     # no 500 samples before the alarm
    assert churn.loc[100, "churn_after"] == 0 and not churn.loc[100, "truncated"]
    assert churn.loc[900, "truncated"]                    # the stream ends before 900 + 500
    # Events not logged (baseline): event-based values are NaN, never 0.
    blind = m.alarm_churn(None, n_rules, [600], Hc=100).iloc[0]
    assert math.isnan(blind["churn_after"]) and blind["net_rule_change"] == 0


def test_rule_survival_r0_is_the_h1_signature(runs_dir):
    run = load(runs_dir, "sea_abrupt", "R0")
    surv = m.rule_survival(run.events, run.alarm_ts, run.n)
    # Only rules 10 and 11: rules 0-2 predate every alarm, rule 3 (t=2800) is 1800 samples
    # after the alarm at 1000, outside its 500-sample window.
    assert surv["rule_id"].tolist() == [10, 11]
    assert surv["lifetime"].tolist() == [0, 0] and not surv["censored"].any()
    s = m.survival_summary(surv)
    assert s["n_rules_after_alarm"] == 2
    assert s["frac_removed_same_step"] == 1.0
    assert s["frac_survive_100"] == 0.0 and s["frac_survive_500"] == 0.0


def test_rule_survival_r1_rules_live_on(runs_dir):
    run = load(runs_dir, "sea_abrupt", "R1")
    surv = m.rule_survival(run.events, run.alarm_ts, run.n).set_index("rule_id")
    assert surv.loc[10, "censored"] and surv.loc[10, "lifetime"] == 6000 - 3060
    assert surv.loc[11, "lifetime"] == 300 and surv.loc[11, "removal_event"] == "remove_cap"
    assert (surv["alarm"] == 3050).all()
    s = m.survival_summary(surv.reset_index())
    assert s["frac_removed_same_step"] == 0.0
    assert s["frac_survive_100"] == 1.0
    assert s["frac_survive_500"] == 0.5        # rule 10 yes, rule 11 (300 steps) no


def test_survival_leaves_out_rules_not_observed_long_enough():
    # Rule created 50 steps before the end and still alive: we cannot say if it lives 100 steps.
    events = pd.DataFrame([fk.ev(900, "drift_response"), fk.ev(950, "create", 7, 0, 1)])
    s = m.survival_summary(m.rule_survival(events, [900], n=1000))
    assert s["n_rules_after_alarm"] == 1 and s["frac_removed_same_step"] == 0.0
    assert math.isnan(s["frac_survive_100"])
    # No rule created after any alarm -> everything NaN, count 0.
    empty = m.survival_summary(m.rule_survival(events, [], n=1000))
    assert empty["n_rules_after_alarm"] == 0 and math.isnan(empty["frac_removed_same_step"])


def test_removal_ages(runs_dir):
    ages = m.removal_ages(load(runs_dir, "sea_abrupt", "R1").events)
    assert ages["event"].tolist() == ["merge", "remove_cap", "remove_cap"]
    assert ages["rule_age"].tolist() == [0, 3060, 300]
    assert len(m.removal_ages(load(runs_dir, "sea_none", "R0").events)) == 0


# ----------------------------------------------------------------------------------------------
# Alarms
# ----------------------------------------------------------------------------------------------
def test_classify_alarms_with_known_drift():
    table, missed = m.classify_alarms([1000, 3050, 3300], [3000], "abrupt", n=6000)
    assert table["is_false"].tolist() == [True, False, True]   # only the first hit is a detection
    assert table.loc[1, "delay"] == 50 and table.loc[1, "drift"] == 3000
    assert missed == 0


def test_classify_alarms_missed_none_and_unknown():
    _, missed = m.classify_alarms([4100], [3000], "abrupt", n=6000)   # later than d + 1000
    assert missed == 1
    table, missed = m.classify_alarms([10, 20], [], "none", n=100)
    assert table["is_false"].tolist() == [True, True] and missed == 0
    table, missed = m.classify_alarms([10, 20], [], "unknown", n=100)
    assert table["is_false"].isna().all() and math.isnan(missed)


def test_false_alarm_cost_known_values(runs_dir):
    # sea_none: alarms at 100, 1000, 2500, 3800 (n=4000). R2 runs at 0.8 in [1001, 1501).
    run = load(runs_dir, "sea_none", "R2")
    cost = m.alarm_accuracy_change(run.correct, run.alarm_ts).set_index("alarm")
    assert cost.loc[1000, "delta"] == pytest.approx(-0.1)     # 0.8 after, 0.9 before
    assert cost.loc[2500, "delta"] == pytest.approx(0.0)
    assert math.isnan(cost.loc[100, "delta"])                 # no 500 samples before
    assert math.isnan(cost.loc[3800, "delta"])                # no 500 samples after
    r4 = load(runs_dir, "sea_none", "R4")
    assert m.alarm_accuracy_change(r4.correct, [1000]).loc[0, "delta"] == pytest.approx(-0.4)


# ----------------------------------------------------------------------------------------------
# Per-run summary and loading
# ----------------------------------------------------------------------------------------------
def test_run_summary_abrupt_r0(runs_dir):
    s = m.run_summary(load(runs_dir, "sea_abrupt", "R0"))
    assert (s["stream"], s["seed"], s["variant"], s["trigger"]) == ("sea_abrupt", 1, "R0", "adwin")
    assert s["accuracy"] == pytest.approx((5200 * 0.9 + 800 * 0.5) / 6000)
    assert s["mean_drop"] == pytest.approx(0.4) and s["mean_recovery_time"] == 1243
    assert s["n_drifts_evaluated"] == 1 and s["frac_censored"] == 0.0
    assert (s["n_alarms"], s["n_false_alarms"], s["n_detected"], s["n_missed"]) == (2, 1, 1, 0)
    assert s["mean_detection_delay"] == 50
    assert s["mean_false_alarm_delta"] == pytest.approx(0.0)
    assert (s["total_created"], s["total_removed"], s["total_churn"]) == (6, 3, 9)
    assert s["mean_churn_after_alarm"] == 2.0       # (0 + 4) / 2 alarms
    assert s["frac_removed_same_step"] == 1.0
    assert s["median_removal_age"] == 0.0
    assert s["us_per_sample"] == 51.0 and s["peak_mem_kb"] == 1010.0


def test_run_summary_baseline_has_nan_for_event_metrics(runs_dir):
    s = m.run_summary(load(runs_dir, "sea_abrupt", "baseline"))
    assert s["mean_recovery_time"] == 1243          # accuracy metrics still work
    assert s["n_alarms"] == 0
    for key in ("total_created", "total_churn", "mean_churn_after_alarm",
                "frac_removed_same_step", "frac_survive_100", "median_removal_age"):
        assert math.isnan(s[key]), key
    assert s["mean_n_rules"] > 0                    # n_rules comes from per_sample, not events


def test_run_summary_edge_cases(runs_dir):
    none = m.run_summary(load(runs_dir, "sea_none", "R2"))
    assert none["n_drifts"] == 0 and math.isnan(none["mean_recovery_time"])
    assert math.isnan(none["frac_censored"])
    assert none["n_false_alarms"] == 4 and none["n_missed"] == 0
    assert none["mean_false_alarm_delta"] == pytest.approx(-0.05)   # mean of -0.1 and 0.0
    assert math.isnan(none["peak_mem_kb"])           # memory not measured in this run

    early = m.run_summary(load(runs_dir, "edge_early", "R0"))
    assert early["n_drifts"] == 1 and early["n_drifts_evaluated"] == 0
    assert math.isnan(early["mean_drop"])

    never = m.run_summary(load(runs_dir, "edge_never", "R0"))
    assert never["n_censored"] == 1 and never["frac_censored"] == 1.0

    rec = m.run_summary(load(runs_dir, "edge_recurring", "R0"))
    assert rec["n_missed"] == 2 and rec["n_alarms"] == 0
    assert rec["frac_censored"] == 0.5


def test_seed_two_differs_from_seed_one(runs_dir):
    s1 = m.run_summary(load(runs_dir, "sea_abrupt", "R0", seed=1))
    s2 = m.run_summary(load(runs_dir, "sea_abrupt", "R0", seed=2))
    assert s2["mean_recovery_time"] == s1["mean_recovery_time"] + 20
    assert math.isnan(s2["peak_mem_kb"])


def test_load_runs_and_tables(runs_dir):
    runs = m.load_runs(runs_dir)
    assert len(runs) == 93
    summary = m.summarize_runs(runs)
    assert len(summary) == 93 and summary["run_id"].is_unique
    drifts = pd.concat([m.drift_table(r) for r in runs], ignore_index=True)
    assert len(drifts) == 60 + 1 + 1 + 2             # sea_none contributes no rows
    alarms = pd.concat([m.alarm_table(r) for r in runs], ignore_index=True)
    assert {"alarm", "is_false", "delta", "churn_after", "variant"} <= set(alarms.columns)


def test_loading_fails_loudly(runs_dir, tmp_path):
    with pytest.raises(FileNotFoundError):
        m.load_runs(tmp_path / "does_not_exist")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        m.load_runs(tmp_path / "empty")

    src = runs_dir / "sea_abrupt__s1__R0__adwin"
    # Unfinished run (no summary.json): an error by default, skipped only on request.
    broken = tmp_path / "runs" / src.name
    shutil.copytree(src, broken)
    (broken / "summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        m.load_runs(tmp_path / "runs")
    shutil.copytree(src, tmp_path / "runs" / "copy_ok")
    assert len(m.load_runs(tmp_path / "runs", skip_incomplete=True)) == 1

    # Alarm column and summary.json disagree.
    bad = tmp_path / "bad" / src.name
    shutil.copytree(src, bad)
    summary = json.loads((bad / "summary.json").read_text())
    summary["alarm_ts"] = [1]
    (bad / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="alarm"):
        m.load_run(bad)

    # Missing key in summary.json.
    del summary["us_per_sample"]
    (bad / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(KeyError):
        m.load_run(bad)

    # Wrong columns in per_sample.csv.
    bad2 = tmp_path / "bad2" / src.name
    shutil.copytree(src, bad2)
    pd.read_csv(bad2 / "per_sample.csv").drop(columns="alarm").to_csv(
        bad2 / "per_sample.csv", index=False)
    with pytest.raises(ValueError, match="columns"):
        m.load_run(bad2)
