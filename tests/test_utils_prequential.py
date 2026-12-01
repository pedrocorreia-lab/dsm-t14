"""Prequential runner: call order, output files, no overwriting, config expansion, CLI."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.run_experiments import expand_runs, load_config, main
from src.contracts import EVENT_COLUMNS, StreamModel
from src.proposed.factory import make_model
from src.utils.prequential import (
    INDEX_COLUMNS,
    PER_SAMPLE_COLUMNS,
    SUMMARY_KEYS,
    collect_provenance,
    run_one,
    run_prequential,
    update_index,
)
from src.utils.streams import make_stream
from src.utils.triggers import make_trigger


class DummyModel:
    """A fake model that writes down every call, to check the order the runner uses.

    It predicts the last label it was shown, and counts one "rule" per drift response.
    """

    def __init__(self, emit_events: bool = True):
        self.calls: list[tuple] = []      # ("predict", i) / ("learn", i, y) / ("drift", t)
        self.events: list[dict] = []
        self._n_predicted = 0
        self._n_learned = 0
        self._last_y = 0
        self._n_drifts = 0
        self._emit = emit_events

    @property
    def n_rules_(self) -> int:
        return 1 + self._n_drifts

    def predict_one(self, x) -> int:
        # The i-th prediction must come when exactly i samples have been learned:
        # the model has not been trained on the sample it is asked to predict.
        assert self._n_learned == self._n_predicted, "learn_one was called before predict_one"
        self.calls.append(("predict", self._n_predicted))
        self._n_predicted += 1
        return self._last_y

    def learn_one(self, x, y) -> None:
        assert self._n_predicted == self._n_learned + 1, "learn_one without a prediction first"
        self.calls.append(("learn", self._n_learned, int(y)))
        self._n_learned += 1
        self._last_y = int(y)

    def on_drift(self, t: int) -> None:
        assert self._n_learned == t + 1, "on_drift must come right after learn_one of step t"
        self.calls.append(("drift", t))
        self._n_drifts += 1
        if self._emit:
            self.events.append(
                {"t": t, "event": "drift_response", "rule_id": -1, "rule_age": 0, "rule_support": 0.0}
            )


def _dummy_factory(variant, n_features, n_classes, params):
    return DummyModel()


def _spec(tmp_path, **over):
    spec = {
        "config_name": "test", "stream": "sea_abrupt", "seed": 1, "n": 600, "scaling": "global",
        "variant": "R0", "trigger": "oracle", "stream_params": {}, "model_params": {},
        "trigger_params": {}, "measure_memory": False, "random_seed": 1001,
        "out_root": str(tmp_path / "runs"), "force": False,
        "provenance": {"git_commit": "test", "git_dirty": False, "versions": {}},
    }
    spec.update(over)
    return spec


# ---- the loop ------------------------------------------------------------------------
def test_dummy_model_satisfies_the_contract():
    assert isinstance(DummyModel(), StreamModel)


def test_order_is_predict_learn_trigger_drift():
    stream = make_stream("sea_recurring", seed=1, n=300, scaling="global")
    model = DummyModel()
    res = run_prequential(model, stream, make_trigger("oracle", drift_points=stream.drift_points))

    expected = []
    for t in range(300):
        expected += [("predict", t), ("learn", t, int(stream.y[t]))]
        if t in stream.drift_points:
            expected.append(("drift", t))
    assert model.calls == expected

    # The prediction at t is the label of t-1 (what the dummy knew then), never y[t] itself.
    assert res["y_hat"][0] == 0
    assert np.array_equal(res["y_hat"][1:], stream.y[:-1])
    # Alarms and rule counts are recorded at the step where they happen.
    assert list(np.flatnonzero(res["alarm"])) == stream.drift_points
    d1, d2 = stream.drift_points
    assert res["n_rules"][d1 - 1] == 1 and res["n_rules"][d1] == 2 and res["n_rules"][d2] == 3
    assert res["runtime_s"] > 0


def test_trigger_receives_the_error_of_the_current_step():
    stream = make_stream("sea_none", seed=2, n=200, scaling="global")
    seen = []

    class Spy:
        name = "spy"

        def update(self, error, t):
            seen.append((t, error))
            return False

    res = run_prequential(DummyModel(), stream, Spy())
    assert seen == [(t, int(res["y_hat"][t] != stream.y[t])) for t in range(200)]


def test_stream_arrays_are_not_modified_by_the_run():
    stream = make_stream("sea_abrupt", seed=1, n=300, scaling="global")
    X0, y0 = stream.X.copy(), stream.y.copy()
    run_prequential(make_model("baseline", 3, 2, {}), stream, make_trigger("none"))
    assert np.array_equal(stream.X, X0) and np.array_equal(stream.y, y0)


# ---- files ---------------------------------------------------------------------------
def test_run_one_writes_the_contract_files(tmp_path):
    out = run_one(_spec(tmp_path), model_factory=_dummy_factory)
    assert out["status"] == "done" and out["run_id"] == "sea_abrupt__s1__R0__oracle"
    run_dir = tmp_path / "runs" / out["run_id"]
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "config.json", "events.csv", "per_sample.csv", "summary.json",
    ]
    assert not list((tmp_path / "runs").glob("*.tmp"))  # the temporary folder is gone

    ps = pd.read_csv(run_dir / "per_sample.csv")
    assert list(ps.columns) == PER_SAMPLE_COLUMNS and len(ps) == 600
    assert all(pd.api.types.is_integer_dtype(ps[c]) for c in ps.columns)
    assert list(ps["t"]) == list(range(600))
    assert np.array_equal(ps["correct"], (ps["y"] == ps["y_hat"]).astype(int))
    assert set(ps["alarm"].unique()) <= {0, 1} and ps["alarm"].sum() == 1

    ev = pd.read_csv(run_dir / "events.csv")
    assert list(ev.columns) == EVENT_COLUMNS and len(ev) == 1 and ev["t"][0] == 300

    summary = json.loads((run_dir / "summary.json").read_text())
    assert list(summary) == SUMMARY_KEYS
    assert summary["n"] == 600 and summary["n_alarms"] == 1 and summary["alarm_ts"] == [300]
    assert summary["drift_points"] == [300] and summary["drift_type"] == "abrupt"
    assert summary["final_acc"] == pytest.approx(ps["correct"].mean())
    assert summary["us_per_sample"] == pytest.approx(summary["runtime_s"] / 600 * 1e6)
    assert summary["peak_mem_kb"] is None  # not measured in this run

    config = json.loads((run_dir / "config.json").read_text())
    for key in ["stream", "seed", "n", "variant", "trigger", "scaling", "stream_params",
                "model_params", "trigger_params", "git_commit", "versions", "timestamp"]:
        assert key in config, key


def test_events_file_has_a_header_even_when_empty(tmp_path):
    out = run_one(_spec(tmp_path, trigger="none"), model_factory=_dummy_factory)
    text = (tmp_path / "runs" / out["run_id"] / "events.csv").read_text().strip()
    assert text == ",".join(EVENT_COLUMNS)


def test_bad_events_fail_loudly(tmp_path):
    class BadEvents(DummyModel):
        def on_drift(self, t):
            self.events.append({"t": t, "event": "explode"})

    with pytest.raises(ValueError, match="event 0"):
        run_one(_spec(tmp_path), model_factory=lambda *a: BadEvents())
    assert not (tmp_path / "runs" / "sea_abrupt__s1__R0__oracle").exists()


def test_existing_run_is_skipped_unless_forced(tmp_path):
    spec = _spec(tmp_path)
    assert run_one(spec, model_factory=_dummy_factory)["status"] == "done"
    marker = tmp_path / "runs" / "sea_abrupt__s1__R0__oracle" / "summary.json"
    marker.write_text('{"sentinel": true}')

    assert run_one(spec, model_factory=_dummy_factory)["status"] == "skipped"
    assert json.loads(marker.read_text()) == {"sentinel": True}  # untouched

    assert run_one({**spec, "force": True}, model_factory=_dummy_factory)["status"] == "done"
    assert "final_acc" in json.loads(marker.read_text())


def test_force_keeps_the_old_run_if_the_new_one_crashes(tmp_path):
    # Review of PR #3: --force used to delete the old folder before the new run existed.
    spec = _spec(tmp_path)
    run_one(spec, model_factory=_dummy_factory)
    summary = tmp_path / "runs" / "sea_abrupt__s1__R0__oracle" / "summary.json"
    before = summary.read_text()

    def crashing_factory(*args):
        raise RuntimeError("crash in the new run")

    with pytest.raises(RuntimeError, match="crash in the new run"):
        run_one({**spec, "force": True}, model_factory=crashing_factory)
    assert summary.read_text() == before  # the old result is still there, unchanged
    assert sorted(p.name for p in (tmp_path / "runs").iterdir()) == ["sea_abrupt__s1__R0__oracle"]


def test_existing_run_with_other_settings_is_not_silently_skipped(tmp_path):
    # Same run_id (stream, seed, variant, trigger) but another n: e.g. smoke vs MVE.
    run_one(_spec(tmp_path, n=300), model_factory=_dummy_factory)
    with pytest.raises(ValueError, match=r"different settings.*n: existing=300, now=600"):
        run_one(_spec(tmp_path, n=600), model_factory=_dummy_factory)
    with pytest.raises(ValueError, match="model_params"):
        run_one(_spec(tmp_path, n=300, model_params={"grace_period": 1}),
                model_factory=_dummy_factory)
    # The existing run was left untouched.
    summary = tmp_path / "runs" / "sea_abrupt__s1__R0__oracle" / "summary.json"
    assert json.loads(summary.read_text())["n"] == 300


def test_memory_is_measured_in_a_separate_pass(tmp_path):
    made = []

    def factory(*args):
        made.append(DummyModel())
        return made[-1]

    out = run_one(_spec(tmp_path, measure_memory=True), model_factory=factory)
    summary = json.loads((tmp_path / "runs" / out["run_id"] / "summary.json").read_text())
    assert summary["peak_mem_kb"] > 0
    assert len(made) == 2  # one model for the timed pass, a fresh one for the memory pass


def test_random_trigger_fires_as_often_as_adwin_did_with_r0(tmp_path):
    spec = _spec(tmp_path, variant="R1", trigger="random")
    with pytest.raises(FileNotFoundError, match="sea_abrupt__s1__R0__adwin"):
        run_one(spec, model_factory=_dummy_factory)

    ref = tmp_path / "runs" / "sea_abrupt__s1__R0__adwin"
    ref.mkdir(parents=True)
    (ref / "summary.json").write_text(json.dumps({"n_alarms": 7}))

    out = run_one(spec, model_factory=_dummy_factory)
    run_dir = tmp_path / "runs" / out["run_id"]
    assert json.loads((run_dir / "summary.json").read_text())["n_alarms"] == 7
    info = json.loads((run_dir / "config.json").read_text())["trigger_info"]
    assert info == {"n": 600, "n_firings": 7, "seed": 1001}


def test_missing_spec_key_and_unknown_variant_fail(tmp_path):
    spec = _spec(tmp_path)
    del spec["scaling"]
    with pytest.raises(KeyError, match="scaling"):
        run_one(spec, model_factory=_dummy_factory)
    with pytest.raises(ValueError, match="Unknown variant"):
        run_one(_spec(tmp_path, variant="R7"), model_factory=_dummy_factory)


# ---- the real baseline through the runner ---------------------------------------------
def test_baseline_through_the_runner_matches_a_hand_written_loop(tmp_path):
    out = run_one(_spec(tmp_path, variant="baseline", trigger="adwin", n=800))
    ps = pd.read_csv(tmp_path / "runs" / out["run_id"] / "per_sample.csv")

    stream = make_stream("sea_abrupt", seed=1, n=800, scaling="global")
    model = make_model("baseline", 3, 2, {})
    preds, rules = [], []
    for t in range(800):
        preds.append(model.predict_one(stream.X[t]))
        model.learn_one(stream.X[t], int(stream.y[t]))
        rules.append(model.n_rules_)
    assert list(ps["y_hat"]) == preds and list(ps["n_rules"]) == rules
    assert out["final_acc"] > 0.6  # it does learn SEA
    # The baseline is not instrumented: no events, whatever the trigger did.
    assert len(pd.read_csv(tmp_path / "runs" / out["run_id"] / "events.csv")) == 0


def test_provenance_has_commit_and_versions():
    prov = collect_provenance()
    assert len(prov["git_commit"]) == 40 and isinstance(prov["git_dirty"], bool)
    assert {"python", "numpy", "pandas", "river"} <= set(prov["versions"])


def test_git_dirty_counts_new_code_files_but_not_other_untracked_files(tmp_path):
    # Review of PR #3: a new, never-committed module in src/ used to leave git_dirty false.
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    assert collect_provenance(tmp_path)["git_dirty"] is False

    (tmp_path / "notes.md").write_text("draft\n")           # untracked, outside code folders
    assert collect_provenance(tmp_path)["git_dirty"] is False

    (tmp_path / "src" / "new_module.py").write_text("y = 2\n")  # untracked code
    assert collect_provenance(tmp_path)["git_dirty"] is True
    (tmp_path / "src" / "new_module.py").unlink()

    (tmp_path / "src" / "a.py").write_text("x = 3\n")          # modified tracked file
    assert collect_provenance(tmp_path)["git_dirty"] is True


# ---- config, index, command line ------------------------------------------------------
def _write_config(tmp_path, **over):
    cfg = {
        "name": "t", "scaling": "global", "n": 300, "seeds": [1, 2],
        "streams": ["sea_abrupt", {"name": "sea_none", "n": 200}],
        "arms": [
            {"variants": ["baseline"], "triggers": ["none"]},
            {"variants": ["R0", "R1"], "triggers": ["adwin"]},
            {"variants": ["R1"], "triggers": ["random", "oracle"], "streams": ["sea_abrupt"]},
        ],
        "measure_memory": False, "random_trigger_seed_offset": 1000,
        "stream_params": {}, "trigger_params": {"adwin": {"delta": 0.002}},
        "model_params": {"baseline": {}, "R0": {}, "R1": {}},
    }
    cfg.update(over)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_expand_runs(tmp_path):
    specs = expand_runs(load_config(_write_config(tmp_path)))
    ids = [f"{s['stream']}__s{s['seed']}__{s['variant']}__{s['trigger']}" for s in specs]
    # per seed: sea_abrupt has 1 + 2 + 2 runs, sea_none has 1 + 2 (the third arm excludes it)
    assert len(ids) == 2 * (5 + 3) and len(set(ids)) == len(ids)
    # random runs come last, because they depend on the R0/adwin runs
    triggers = [s["trigger"] for s in specs]
    assert triggers[-2:] == ["random", "random"] and "random" not in triggers[:-2]
    by_id = dict(zip(ids, specs))
    assert by_id["sea_none__s2__R0__adwin"]["n"] == 200
    assert by_id["sea_abrupt__s2__R1__random"]["random_seed"] == 1002
    assert by_id["sea_abrupt__s1__R0__adwin"]["trigger_params"] == {"delta": 0.002}

    only = expand_runs(load_config(_write_config(tmp_path)), only_variants=["baseline"])
    assert {s["variant"] for s in only} == {"baseline"} and len(only) == 4


def test_config_errors_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")
    cfg = yaml.safe_load(_write_config(tmp_path).read_text())
    del cfg["scaling"]
    cfg["extra"] = 1
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="missing keys.*scaling.*unknown keys.*extra"):
        load_config(tmp_path / "bad.yaml")
    with pytest.raises(ValueError, match="Unknown stream"):
        expand_runs(load_config(_write_config(tmp_path, streams=["sea_abruptt"])))
    with pytest.raises(ValueError, match="no entry for variant"):
        expand_runs(load_config(_write_config(tmp_path, model_params={"baseline": {}})))
    twice = [{"variants": ["baseline"], "triggers": ["none"]}] * 2
    with pytest.raises(ValueError, match="twice"):
        expand_runs(load_config(_write_config(tmp_path, arms=twice)))


def test_cli_dry_run_writes_nothing(tmp_path, capsys):
    out = tmp_path / "runs"
    code = main(["--config", str(_write_config(tmp_path)), "--out", str(out), "--dry-run"])
    assert code == 0 and not out.exists()
    assert "16 runs (dry run" in capsys.readouterr().out


def test_cli_dry_run_flags_existing_runs_with_other_settings(tmp_path, capsys):
    # Review of PR #3: --dry-run used to show "[exists]" even for a run made with other
    # settings (e.g. a smoke run in the MVE folder), which the real run then refuses.
    out = tmp_path / "runs"
    arms = [{"variants": ["baseline"], "triggers": ["none"]}]
    small = _write_config(tmp_path, n=100, seeds=[1], streams=["sea_abrupt"], arms=arms)
    assert main(["--config", str(small), "--out", str(out)]) == 0
    capsys.readouterr()

    assert main(["--config", str(small), "--out", str(out), "--dry-run"]) == 0
    assert "sea_abrupt__s1__baseline__none  n=100  [exists]" in capsys.readouterr().out

    bigger = _write_config(tmp_path, n=200, seeds=[1], streams=["sea_abrupt"], arms=arms)
    assert main(["--config", str(bigger), "--out", str(out), "--dry-run"]) == 0
    assert "[exists with OTHER settings" in capsys.readouterr().out


def test_cli_end_to_end_with_the_baseline_in_two_processes(tmp_path, capsys):
    cfg, out = _write_config(tmp_path), tmp_path / "runs"
    args = ["--config", str(cfg), "--out", str(out), "--variants", "baseline", "--jobs", "2"]
    assert main(args) == 0
    index = pd.read_csv(tmp_path / "runs_index.csv")
    assert list(index.columns) == INDEX_COLUMNS and len(index) == 4
    assert set(index["run_id"]) == {p.name for p in out.iterdir()}
    for run_dir in out.iterdir():
        assert len(pd.read_csv(run_dir / "per_sample.csv")) in (200, 300)

    # Second call: everything is skipped, nothing is rewritten, the index keeps 4 rows.
    stamp = {p.name: (p / "summary.json").stat().st_mtime_ns for p in out.iterdir()}
    capsys.readouterr()
    assert main(args) == 0
    assert "0 done, 4 skipped, 0 failed" in capsys.readouterr().out
    assert stamp == {p.name: (p / "summary.json").stat().st_mtime_ns for p in out.iterdir()}
    assert len(pd.read_csv(tmp_path / "runs_index.csv")) == 4


def test_cli_two_configs_with_shared_run_ids_need_separate_folders(tmp_path, capsys):
    small = _write_config(tmp_path, n=200, streams=["sea_none"], seeds=[1],
                          arms=[{"variants": ["baseline"], "triggers": ["none"]}])
    big_cfg = yaml.safe_load(small.read_text())
    big_cfg["n"] = 300
    big = tmp_path / "big.yaml"
    big.write_text(yaml.safe_dump(big_cfg))
    common = ["--variants", "baseline"]

    assert main(["--config", str(small), "--out", str(tmp_path / "smoke_runs"), *common]) == 0
    # Same folder, other n: the run fails loudly instead of being skipped.
    assert main(["--config", str(big), "--out", str(tmp_path / "smoke_runs"), *common]) == 1
    assert "different settings" in capsys.readouterr().err
    # Own folder: fine, and each folder gets its own index next to it.
    assert main(["--config", str(big), "--out", str(tmp_path / "runs"), *common]) == 0
    assert len(pd.read_csv(tmp_path / "smoke_runs_index.csv")) == 1
    assert len(pd.read_csv(tmp_path / "runs_index.csv")) == 1


def test_cli_reports_failures_with_a_non_zero_exit_code(tmp_path, capsys):
    # R0 belongs to WS-A; when it is not implemented the run must fail visibly, not be skipped.
    # (When WS-A lands, this test still passes through the other branch.)
    try:
        make_model("R0", 3, 2, {})
    except NotImplementedError:
        cfg, out = _write_config(tmp_path, seeds=[1], streams=["sea_none"],
                                 arms=[{"variants": ["R0"], "triggers": ["adwin"]}]), tmp_path / "runs"
        assert main(["--config", str(cfg), "--out", str(out)]) == 1
        captured = capsys.readouterr()
        assert "failed" in captured.out and "NotImplementedError" in captured.err
        assert not (out / "sea_none__s1__R0__adwin").exists()


def test_update_index_ignores_unfinished_runs(tmp_path):
    spec = _spec(tmp_path)
    other = _spec(tmp_path, seed=2)
    run_one(spec, model_factory=_dummy_factory)
    n = update_index(tmp_path / "runs_index.csv", tmp_path / "runs", [spec, other])
    assert n == 1
    row = pd.read_csv(tmp_path / "runs_index.csv").iloc[0]
    assert row["run_id"] == "sea_abrupt__s1__R0__oracle" and row["variant"] == "R0"


def test_config_out_key_sets_the_folder_and_cli_overrides_it(tmp_path, capsys):
    cfg = yaml.safe_load(_write_config(tmp_path, seeds=[1], streams=["sea_none"],
                                       arms=[{"variants": ["baseline"], "triggers": ["none"]}]).read_text())
    cfg["out"] = str(tmp_path / "cap20_runs")
    path = tmp_path / "with_out.yaml"
    path.write_text(yaml.safe_dump(cfg))

    assert main(["--config", str(path), "--variants", "baseline"]) == 0
    assert (tmp_path / "cap20_runs" / "sea_none__s1__baseline__none").is_dir()
    assert len(pd.read_csv(tmp_path / "cap20_runs_index.csv")) == 1

    assert main(["--config", str(path), "--variants", "baseline", "--out", str(tmp_path / "other")]) == 0
    assert (tmp_path / "other" / "sea_none__s1__baseline__none").is_dir()

    assert load_config(_write_config(tmp_path))["out"] == "results/runs"   # default
    cfg["out"] = ""
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="out must be"):
        load_config(path)
