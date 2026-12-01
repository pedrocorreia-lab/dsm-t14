"""The shipped configs must load, expand to the intended runs and respect the seed protocol."""

from collections import Counter, defaultdict
from pathlib import Path

import pytest

from experiments.run_experiments import expand_runs, load_config
from src.contracts import VARIANTS
from src.proposed.factory import make_model
from src.utils.prequential import SAME_RUN_KEYS, make_run_id
from src.utils.streams import STREAM_DEFAULTS, STREAM_NAMES, _resolve_params
from src.utils.triggers import TRIGGER_DEFAULTS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "experiments" / "configs"
CONFIGS = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
BLOBS_DRIFT = {"blobs_swap", "blobs_gradual", "blobs_recurring"}


def _runs(name):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    return cfg, expand_runs(cfg)


def test_the_expected_configs_exist():
    assert set(CONFIGS) == {"smoke", "mve", "main", "main_cap20", "reference_global", "full"}


@pytest.mark.parametrize("name", CONFIGS)
def test_config_is_valid(name):
    cfg, specs = _runs(name)
    assert cfg["name"] == name and specs
    # Final-result seeds stay below 100; seeds >= 100 are reserved for tuning.
    assert all(seed < 100 for seed in cfg["seeds"])
    for spec in specs:
        # Every stream / trigger parameter in the file is one the code really accepts.
        _resolve_params(spec["stream"], spec["stream_params"])
        assert set(spec["trigger_params"]) <= set(TRIGGER_DEFAULTS[spec["trigger"]])
    assert set(cfg["stream_params"]) <= set(STREAM_DEFAULTS)


@pytest.mark.parametrize("name", CONFIGS)
def test_model_params_are_accepted_by_make_model(name):
    # make_model rejects unknown keys, so a misspelt parameter name would make every run
    # of that variant fail. Build each variant once with the params from the config.
    # A variant that is not implemented on this branch yet (NotImplementedError) is
    # skipped; after integration with WS-A every variant is checked.
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    for variant, params in cfg["model_params"].items():
        try:
            model = make_model(variant, 3, 2, dict(params or {}))
        except NotImplementedError:
            continue
        assert model.n_rules_ >= 0


def test_configs_sharing_a_folder_agree_on_every_shared_run():
    # Several configs write to results/runs (mve, main, full). A run_id they share must have
    # exactly the same settings, otherwise the second config would stop with an error
    # ("exists with different settings") instead of reusing the run.
    seen = defaultdict(dict)  # out folder -> run_id -> (config name, settings)
    for name in CONFIGS:
        cfg, specs = _runs(name)
        for s in specs:
            run_id = make_run_id(s["stream"], s["seed"], s["variant"], s["trigger"])
            settings = {k: s[k] for k in SAME_RUN_KEYS}
            if run_id in seen[cfg["out"]]:
                other, other_settings = seen[cfg["out"]][run_id]
                assert settings == other_settings, f"{run_id}: {name} and {other} disagree"
            else:
                seen[cfg["out"]][run_id] = (name, settings)


def test_output_folders():
    outs = {name: load_config(CONFIG_DIR / f"{name}.yaml")["out"] for name in CONFIGS}
    assert outs == {
        "smoke": "results/smoke_runs", "mve": "results/runs", "main": "results/runs",
        "full": "results/runs", "main_cap20": "results/runs_cap20",
        "reference_global": "results/runs_global",
    }


def test_warmup_is_the_main_scaling_and_global_only_the_reference():
    for name in CONFIGS:
        expected = "global" if name == "reference_global" else "warmup"
        assert load_config(CONFIG_DIR / f"{name}.yaml")["scaling"] == expected, name


def test_smoke_covers_every_variant_and_trigger_quickly():
    cfg, specs = _runs("smoke")
    assert {s["variant"] for s in specs} == set(VARIANTS)
    assert {s["trigger"] for s in specs} == {"none", "adwin", "oracle", "random"}
    assert {(s["stream"], s["seed"], s["n"]) for s in specs} == {("blobs_swap", 1, 1000)}


def test_mve_matches_the_protocol_and_is_part_of_main():
    cfg, specs = _runs("mve")
    assert {(s["stream"], s["n"]) for s in specs} == {("blobs_swap", 10000)}
    assert sorted({s["seed"] for s in specs}) == [1, 2, 3, 4, 5]
    assert Counter((s["variant"], s["trigger"]) for s in specs) == {
        ("baseline", "none"): 5, ("R0", "adwin"): 5, ("R1", "adwin"): 5,
    }
    main_ids = {make_run_id(s["stream"], s["seed"], s["variant"], s["trigger"]) for s in _runs("main")[1]}
    assert {make_run_id(s["stream"], s["seed"], s["variant"], s["trigger"]) for s in specs} <= main_ids


def _check_main_layout(specs):
    assert {s["stream"] for s in specs} == BLOBS_DRIFT | {"blobs_none", "agrawal_abrupt"}
    assert sorted({s["seed"] for s in specs}) == list(range(1, 11))
    assert {s["variant"] for s in specs} == set(VARIANTS)
    for s in specs:
        if s["trigger"] in ("oracle", "random"):
            assert s["stream"] in BLOBS_DRIFT | {"agrawal_abrupt"}
            assert s["variant"] not in ("baseline", "R0")
        if s["variant"] == "baseline":
            assert s["trigger"] == "none"
        assert s["n"] == 10000
    # 5 streams x 10 seeds x (1 baseline + 5 adwin) + 4 streams x 10 seeds x 4 variants x 2
    assert len(specs) == 5 * 10 * 6 + 4 * 10 * 4 * 2


def test_main_and_main_cap20_differ_only_in_the_rule_cap():
    _, main = _runs("main")
    _, cap20 = _runs("main_cap20")
    _check_main_layout(main)
    _check_main_layout(cap20)
    assert len(main) == len(cap20)
    for a, b in zip(main, cap20):
        assert "max_rules" not in a["model_params"]        # original cap (5, the default)
        assert b["model_params"] == {**a["model_params"], "max_rules": 20}
        rest = [k for k in SAME_RUN_KEYS if k != "model_params"]
        assert {k: a[k] for k in rest} == {k: b[k] for k in rest}


def test_reference_global_is_small_and_uses_the_original_scaling():
    cfg, specs = _runs("reference_global")
    assert cfg["scaling"] == "global"
    assert {s["variant"] for s in specs} == {"baseline", "R0"}
    assert {s["stream"] for s in specs} == {"blobs_swap", "sea_abrupt", "agrawal_abrupt"}


def test_full_covers_every_stream():
    cfg, specs = _runs("full")
    assert {s["stream"] for s in specs} == set(STREAM_NAMES)
    assert sorted({s["seed"] for s in specs}) == list(range(1, 11))
    assert {s["variant"] for s in specs} == set(VARIANTS)
    with_points = BLOBS_DRIFT | {"sea_abrupt", "agrawal_abrupt", "agrawal_gradual", "sea_recurring"}
    for s in specs:
        if s["trigger"] in ("oracle", "random"):
            assert s["stream"] in with_points and s["variant"] not in ("baseline", "R0")
        if s["variant"] == "baseline":
            assert s["trigger"] == "none"
        assert s["n"] == (45312 if s["stream"] == "elec2" else 10000)
    # 11 streams x 10 seeds x (1 baseline + 5 adwin) + 7 streams x 10 seeds x 4 variants x 2
    assert len(specs) == 11 * 10 * 6 + 7 * 10 * 4 * 2
