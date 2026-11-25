"""The fake result set must follow the results contract (CLAUDE.md section 4) exactly,
otherwise the metric tests built on it prove nothing about real runs."""

import json

import pandas as pd
import pytest

from src.contracts import EVENT_COLUMNS, EVENT_TYPES
from tests.fixtures import make_fake_runs as fk


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d)
    return d


def test_number_of_runs_and_index(results_dir):
    # 2 abrupt streams x 5 seeds x 6 variants + sea_none 5 x 6 + 3 edge cases
    run_dirs = sorted(p for p in (results_dir / "runs").iterdir() if p.is_dir())
    assert len(run_dirs) == 2 * 5 * 6 + 5 * 6 + 3
    index = pd.read_csv(results_dir / "runs_index.csv")
    assert list(index.columns) == fk.INDEX_COLUMNS
    assert sorted(index["run_id"]) == sorted(p.name for p in run_dirs)


def test_every_run_has_the_contract_files_and_columns(results_dir):
    for run in (results_dir / "runs").iterdir():
        ps = pd.read_csv(run / "per_sample.csv")
        assert list(ps.columns) == ["t", "y", "y_hat", "correct", "n_rules", "alarm"]
        assert all(str(dt).startswith("int") for dt in ps.dtypes)
        assert ps["t"].tolist() == list(range(len(ps)))
        assert ((ps["y"] == ps["y_hat"]).astype(int) == ps["correct"]).all()

        events = pd.read_csv(run / "events.csv")
        assert list(events.columns) == EVENT_COLUMNS
        assert set(events["event"]) <= set(EVENT_TYPES)

        summary = json.loads((run / "summary.json").read_text())
        assert set(summary) == {"n", "final_acc", "n_alarms", "alarm_ts", "drift_points",
                                "drift_type", "runtime_s", "us_per_sample", "peak_mem_kb"}
        assert summary["n"] == len(ps)
        assert summary["alarm_ts"] == ps.index[ps["alarm"] == 1].tolist()

        config = json.loads((run / "config.json").read_text())
        assert run.name == fk.run_id_of(config["stream"], config["seed"], config["variant"],
                                        config["trigger"])


def test_baseline_has_header_only_events_and_no_alarms(results_dir):
    run = results_dir / "runs" / "sea_abrupt__s1__baseline__none"
    assert (run / "events.csv").read_text().strip() == ",".join(EVENT_COLUMNS)
    assert pd.read_csv(run / "per_sample.csv")["alarm"].sum() == 0


def test_accuracy_levels_are_exact_in_any_500_window(results_dir):
    # sea_abrupt seed 1 R0: 0.9 before 3000, 0.5 in [3000, 3800), 0.9 afterwards.
    c = pd.read_csv(results_dir / "runs" / "sea_abrupt__s1__R0__adwin" / "per_sample.csv")["correct"]
    assert c[2500:3000].sum() == 450      # pre-drift level 0.9
    assert c[1234:1734].sum() == 450      # any window start gives the same count
    assert c[3000:3500].sum() == 250      # 0.5 after the drift
    assert c[3300:3800].sum() == 250
    assert c[3800:4300].sum() == 450      # recovered
    # sea_none R2: 0.8 in the 500 samples after the alarm at t=1000.
    c = pd.read_csv(results_dir / "runs" / "sea_none__s1__R2__adwin" / "per_sample.csv")["correct"]
    assert c[1001:1501].sum() == 400


def test_n_rules_follows_the_events(results_dir):
    ps = pd.read_csv(results_dir / "runs" / "sea_abrupt__s1__R1__adwin" / "per_sample.csv")
    n_rules = ps["n_rules"]
    assert n_rules[0] == 1 and n_rules[5] == 2 and n_rules[20] == 3
    assert n_rules[2800] == 3             # create + merge in the same step
    assert n_rules[3060] == 3             # rule 10 in, rule 0 out
    assert n_rules[3100] == 4 and n_rules[3399] == 4 and n_rules[3400] == 3


def test_refuses_to_overwrite_an_existing_run(results_dir):
    with pytest.raises(FileExistsError):
        fk.make_fake_results(results_dir)
