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
