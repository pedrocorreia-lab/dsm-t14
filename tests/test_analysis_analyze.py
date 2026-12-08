"""End to end: the analysis script on the fake result set."""

import shutil

import pandas as pd
import pytest

from experiments import analyze as an
from tests.fixtures import make_fake_runs as fk


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d)
    written = an.analyze(d / "runs", d)
    return d, written


def test_all_outputs_are_written(analysed):
    d, written = analysed
    names = {p.relative_to(d).as_posix() for p in written}
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)
    for expected in [
        "tables/metrics_per_run.csv", "tables/drift_metrics.csv", "tables/alarm_metrics.csv",
        "tables/friedman_within_streams.csv", "tables/wilcoxon_vs_control.csv",
        "tables/friedman_across_streams.csv", "tables/accuracy.tex",
        "tables/mean_recovery_time.tex", "tables/wilcoxon_recovery.tex",
        "figures/accuracy_sea_abrupt.pdf", "figures/n_rules_sea_abrupt.pdf",
        "figures/churn_sea_abrupt.pdf", "figures/recovery_sea_abrupt.pdf",
        "figures/accuracy_sea_none.pdf", "figures/cd_accuracy.pdf",
    ]:
        assert expected in names, expected
    # A stream without drift has no recovery figure; nothing is invented for it.
    assert "figures/recovery_sea_none.pdf" not in names


def test_csv_contents_match_the_known_values(analysed):
    d, _ = analysed
    per_run = pd.read_csv(d / "tables" / "metrics_per_run.csv").set_index("run_id")
    assert len(per_run) == 93
    assert per_run.loc["sea_abrupt__s1__R0__adwin", "mean_recovery_time"] == 1243
    assert per_run.loc["sea_abrupt__s1__R1__adwin", "frac_survive_500"] == 0.5
    assert pd.isna(per_run.loc["sea_abrupt__s1__baseline__none", "total_churn"])

    pw = pd.read_csv(d / "tables" / "wilcoxon_vs_control.csv")
    row = pw[(pw["stream"] == "sea_abrupt") & (pw["metric"] == "mean_recovery_time")
             & (pw["variant"] == "R1")].iloc[0]
    assert row["p"] == 0.0625 and row["cliffs_delta"] == -1.0
    assert "baseline" not in set(pw["variant"])       # the baseline is not part of the tests
    assert not set(pw["stream"]) & {"edge_never", "edge_early", "edge_recurring"}  # R0 only

    across = pd.read_csv(d / "tables" / "friedman_across_streams.csv").set_index("metric")
    assert across.loc["accuracy", "n_streams"] == 3


def test_outputs_are_not_replaced_without_force(analysed):
    d, written = analysed
    with pytest.raises(FileExistsError, match="--force"):
        an.analyze(d / "runs", d)
    assert len(an.analyze(d / "runs", d, force=True)) == len(written)


def test_fails_loudly_on_bad_input(analysed, tmp_path):
    d, _ = analysed
    with pytest.raises(FileNotFoundError):
        an.analyze(tmp_path / "no_runs_here", tmp_path / "out")
    with pytest.raises(ValueError, match="no runs with trigger 'oracle'"):
        an.analyze(d / "runs", tmp_path / "out2", trigger="oracle")


def test_baseline_only_folder_writes_per_run_tables_and_exits_cleanly(tmp_path, capsys):
    # Like results/runs_global (whole-stream scaling reference): baseline runs only. The per-run
    # CSV files are the whole output and the command must succeed (exit code 0), not crash.
    full = tmp_path / "full"
    fk.make_fake_results(full, seeds=(1, 2))
    runs = tmp_path / "global" / "runs"
    runs.mkdir(parents=True)
    for run in (full / "runs").iterdir():
        if run.name.split("__")[2] == "baseline":
            shutil.copytree(run, runs / run.name)
    out = tmp_path / "global"
    assert an.main(["--runs", str(runs), "--out", str(out)]) == 0
    assert "only baseline runs" in capsys.readouterr().out
    names = sorted(p.name for p in (out / "tables").iterdir())
    assert names == ["alarm_metrics.csv", "drift_metrics.csv", "metrics_per_run.csv"]
    assert not (out / "figures").exists()
    per_run = pd.read_csv(out / "tables" / "metrics_per_run.csv")
    assert set(per_run["variant"]) == {"baseline"} and len(per_run) == len(list(runs.iterdir()))


def test_rule_survival_table_is_written(analysed):
    # H1 table (added after the review of PR #3): R0 rules created after the alarm are all
    # deleted in the same step; R1 keeps them (known values of the fake result set).
    d, written = analysed
    assert "tables/rule_survival.tex" in {p.relative_to(d).as_posix() for p in written}
    text = (d / "tables" / "rule_survival.tex").read_text(encoding="utf-8")
    assert ("sea\\_abrupt & R0 & 2.0 $\\pm$ 0.0 & 1.00 $\\pm$ 0.00 & 0.00 $\\pm$ 0.00 "
            "& 0.00 $\\pm$ 0.00 \\\\") in text
    assert ("sea\\_abrupt & R1 & 2.0 $\\pm$ 0.0 & 0.00 $\\pm$ 0.00 & 1.00 $\\pm$ 0.00 "
            "& 0.50 $\\pm$ 0.00 \\\\") in text
    assert " & baseline & " not in text    # no event data, so no row


def _random_runs(runs_dir, alarms_per_seed):
    """Random-trigger copies of the fake R1 sea_abrupt run, one per seed, with the given alarms."""
    for seed, alarms in alarms_per_seed.items():
        events = fk._initial_rules() + [fk.ev(a, "drift_response") for a in alarms]
        fk.write_run(
            runs_dir, stream="sea_abrupt", seed=seed, variant="R1", trigger="random",
            correct=fk.build_correct(fk.N_ABRUPT, [(0, 0.9), (fk.DRIFT, 0.5), (fk.DRIFT + 800, 0.9)]),
            n_rules=fk.n_rules_from_events(fk.N_ABRUPT, events), alarm_ts=alarms, events=events,
            drift_points=[fk.DRIFT], drift_type="abrupt")


def test_random_runs_that_never_fired_are_flagged_and_left_out(tmp_path, capsys):
    # Review of PR #3: if R0/adwin had 0 alarms, the random run never fires and is R0 again.
    d = tmp_path / "res"
    fk.make_fake_results(d, seeds=(1, 2, 3))
    _random_runs(d, {1: [], 2: [1500, 3100], 3: [2000]})
    an.analyze(d / "runs", d, trigger="random")
    out = capsys.readouterr().out
    assert "1 random run(s) never fired" in out and "sea_abrupt__s1__R1__random" in out

    per_run = pd.read_csv(d / "tables" / "metrics_per_run.csv").set_index("run_id")
    assert bool(per_run.loc["sea_abrupt__s1__R1__random", "random_never_fired"]) is True
    assert bool(per_run.loc["sea_abrupt__s2__R1__random", "random_never_fired"]) is False
    assert not per_run.loc[per_run["trigger"] != "random", "random_never_fired"].any()


def test_fails_loudly_when_no_random_run_ever_fired(tmp_path):
    d = tmp_path / "res"
    fk.make_fake_results(d, seeds=(1, 2))
    _random_runs(d, {1: [], 2: []})
    with pytest.raises(ValueError, match="2 random run\\(s\\) never fired"):
        an.analyze(d / "runs", d, trigger="random")


@pytest.fixture(scope="module")
def analysed_protocol(tmp_path_factory):
    """The final-design fake set (warm-up, oracle runs, max_rules and timing folders)."""
    d = tmp_path_factory.mktemp("proto_results")
    fk.make_protocol_results(d)
    written = an.analyze(d / "runs", d / "out")
    return d, written


def test_learn_before_and_oracle_outputs_are_written(analysed_protocol):
    d, written = analysed_protocol
    names = {p.relative_to(d / "out").as_posix() for p in written}
    for expected in ["tables/learn_before.tex", "tables/recovery_oracle.tex",
                     "tables/oracle_metrics_per_run.csv", "tables/friedman_oracle.csv",
                     "tables/wilcoxon_oracle_vs_control.csv", "tables/kappa.tex",
                     "tables/mean_k_recovery_time.tex", "tables/wilcoxon_k_recovery.tex",
                     "figures/kappa_shift_abrupt.pdf", "figures/kappa_oracle_shift_abrupt.pdf"]:
        assert expected in names, expected


def test_oracle_set_is_oracle_runs_plus_the_r0_control(analysed_protocol):
    d, _ = analysed_protocol
    orc = pd.read_csv(d / "out" / "tables" / "oracle_metrics_per_run.csv")
    assert set(zip(orc["variant"], orc["trigger"])) == {
        ("R0", "adwin"), ("R1", "oracle"), ("R2", "oracle")}
    assert set(orc["stream"]) == {"shift_abrupt"}          # flat_abrupt has no oracle runs
    row = orc[(orc["variant"] == "R1") & (orc["seed"] == 1)].iloc[0]
    assert row["mean_kappa_post"] == pytest.approx(0.68)    # see test_analysis_kappa.py
    assert row["mean_kappa_learn_before"] == pytest.approx(0.8)   # = R0 before the drift


def test_oracle_statistics_against_r0(analysed_protocol):
    d, _ = analysed_protocol
    pw = pd.read_csv(d / "out" / "tables" / "wilcoxon_oracle_vs_control.csv")
    assert set(pw["variant"]) == {"R1", "R2"}
    row = pw[(pw["metric"] == "mean_kappa_post") & (pw["variant"] == "R1")].iloc[0]
    # 3 seeds, R1 better than R0 on every one: smallest two-sided p is 0.25, |delta| = 1.
    assert row["p"] == pytest.approx(0.25) and abs(row["cliffs_delta"]) == 1.0


def test_learn_before_shows_the_cost_of_reacting_to_a_false_alarm(analysed_protocol):
    d, _ = analysed_protocol
    per_run = pd.read_csv(d / "out" / "tables" / "metrics_per_run.csv").set_index("run_id")
    before = lambda v, t: per_run.loc[fk.run_id_of("shift_abrupt", 1, v, t),
                                      "mean_kappa_learn_before"]
    assert before("R1", "adwin") == pytest.approx(0.6)
    assert before("R0", "adwin") == pytest.approx(0.8) == before("R1", "oracle")
    text = (d / "out" / "tables" / "learn_before.tex").read_text(encoding="utf-8")
    assert "shift\\_abrupt & R1 & 0.600 $\\pm$ 0.000" in text


def test_no_oracle_runs_means_no_oracle_outputs(analysed):
    d, written = analysed
    names = {p.name for p in written}
    assert "recovery_oracle.tex" not in names and "friedman_oracle.csv" not in names


def test_command_line_on_a_minimal_result_set(tmp_path, capsys):
    # Like mve.yaml: one stream, baseline + R0 + R1. Too few variants for Friedman and too few
    # streams for the across-stream test: both are skipped with a message, not with a crash.
    full = tmp_path / "full"
    fk.make_fake_results(full, seeds=(1, 2, 3))
    runs = tmp_path / "mve" / "runs"
    runs.mkdir(parents=True)
    for run in (full / "runs").iterdir():
        stream, _, variant, _ = run.name.split("__")
        if stream == "sea_abrupt" and variant in ("baseline", "R0", "R1"):
            shutil.copytree(run, runs / run.name)
    out = tmp_path / "mve"
    assert an.main(["--runs", str(runs), "--out", str(out)]) == 0
    assert "across-stream test skipped" in capsys.readouterr().out
    assert (out / "figures" / "accuracy_sea_abrupt.pdf").is_file()
    assert not (out / "tables" / "friedman_across_streams.csv").exists()
    pw = pd.read_csv(out / "tables" / "wilcoxon_vs_control.csv")
    assert set(pw["variant"]) == {"R1"}


# ----------------------------------------------------------------------------------------------
# Rule-cap table (max_rules 5 from the main folder + folders with more rules)
# ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def maxrules_out(analysed_protocol):
    d, _ = analysed_protocol
    out = d / "out_maxrules"
    an.main(["--runs", str(d / "runs"), "--out", str(out),
             "--maxrules", str(d / "runs_maxrules10"), "--timing", str(d / "runs_timing")])
    return d, out


def test_maxrules_table_rows_and_known_values(maxrules_out):
    _, out = maxrules_out
    mr = pd.read_csv(out / "tables" / "maxrules_per_run.csv")
    # Only the (stream, variant) pairs of the max_rules folders: shift_abrupt R0 and R1.
    assert set(zip(mr["variant"], mr["max_rules"])) == {("R0", 5), ("R1", 5), ("R0", 10),
                                                       ("R1", 10)}
    assert set(mr["stream"]) == {"shift_abrupt"} and len(mr) == 12        # 4 x 3 seeds
    row = lambda v, k: mr[(mr["variant"] == v) & (mr["max_rules"] == k) & (mr["seed"] == 1)].iloc[0]
    # max_rules 5, R0 never recovers: kappa 0 after the drift. max_rules 10, R0 recovers after
    # 600: [3000, 3600) 300 correct + [3600, 5000) 1260 correct -> accuracy 0.78 -> kappa 0.56.
    assert row("R0", 5)["mean_kappa_post"] == pytest.approx(0.0)
    assert row("R0", 10)["mean_kappa_post"] == pytest.approx(0.56)
    # us/sample: max_rules 5 from the sequential timing runs, not from the parallel main runs.
    assert row("R0", 5)["us_per_sample"] == fk.TIMING_US["R0"]
    assert row("R1", 10)["us_per_sample"] == fk.MAXRULES_US["R1"]
    assert row("R0", 5)["mean_frac_new_removed_same_step"] == 1.0     # H1 signature
    text = (out / "tables" / "maxrules.tex").read_text(encoding="utf-8")
    assert r"shift\_abrupt & R0 & 5 & " in text and r"shift\_abrupt & R0 & 10 & " in text
    lines = [line for line in text.splitlines() if line.startswith(r"shift\_abrupt")]
    assert [line.split(" & ")[1:3] for line in lines] == [["R0", "5"], ["R0", "10"],
                                                          ["R1", "5"], ["R1", "10"]]


def test_maxrules_without_timing_leaves_runtime_empty(analysed_protocol, tmp_path):
    d, _ = analysed_protocol
    an.analyze(d / "runs", tmp_path / "o", maxrules_dirs=[d / "runs_maxrules10"])
    mr = pd.read_csv(tmp_path / "o" / "tables" / "maxrules_per_run.csv")
    assert mr.loc[mr["max_rules"] == 5, "us_per_sample"].isna().all()


def test_maxrules_fails_loudly(analysed_protocol, tmp_path):
    d, _ = analysed_protocol
    with pytest.raises(ValueError, match="pass --maxrules too"):
        an.analyze(d / "runs", tmp_path / "a", timing_dir=d / "runs_timing")
    # The timing folder holds max_rules = 5 runs: passing it as a max_rules folder duplicates them.
    with pytest.raises(ValueError, match="appears twice"):
        an.analyze(d / "runs", tmp_path / "b", maxrules_dirs=[d / "runs_timing"])
