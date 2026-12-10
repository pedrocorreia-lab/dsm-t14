"""The shipped configs must load, expand to the intended runs and respect the seed protocol."""

from collections import Counter
from pathlib import Path

import pytest

from experiments.run_experiments import expand_runs, load_config
from src.contracts import VARIANTS
from src.proposed.factory import make_model
from src.utils.streams import STREAM_DEFAULTS, STREAM_NAMES, _resolve_params
from src.utils.triggers import TRIGGER_DEFAULTS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "experiments" / "configs"
V2_CONFIGS = ["full_v2", "full_v2_extra", "full_v2_maxrules10", "full_v2_maxrules20",
              "full_v2_maxrules50", "full_v2_timing", "full_v2_global"]
ARCHIVED_CONFIGS = ["mve", "mve_all", "full"]  # earlier designs, kept in configs/archive/
ALL_CONFIGS = ["smoke"] + ARCHIVED_CONFIGS + V2_CONFIGS


def _config_path(name):
    folder = CONFIG_DIR / "archive" if name in ARCHIVED_CONFIGS else CONFIG_DIR
    return folder / f"{name}.yaml"


def _runs(name):
    cfg = load_config(_config_path(name))
    return cfg, expand_runs(cfg)


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_config_is_valid(name):
    cfg, specs = _runs(name)
    assert cfg["name"] == name and specs
    # Final-result seeds stay below 100; seeds >= 100 are reserved for tuning.
    assert all(seed < 100 for seed in cfg["seeds"])
    assert all(spec["seed"] < 100 for spec in specs)       # also per-stream seed lists
    for spec in specs:
        # Every stream / trigger parameter in the file is one the code really accepts.
        _resolve_params(spec["stream"], spec["stream_params"])
        assert set(spec["trigger_params"]) <= set(TRIGGER_DEFAULTS[spec["trigger"]])
    assert set(cfg["stream_params"]) <= set(STREAM_DEFAULTS)


@pytest.mark.parametrize("name", ALL_CONFIGS)
def test_model_params_are_accepted_by_make_model(name):
    # make_model rejects unknown keys, so a misspelt parameter name would make every run
    # of that variant fail. Build each variant once with the params from the config.
    # A variant that is not implemented on this branch yet (NotImplementedError) is
    # skipped; after integration with WS-A every variant is checked.
    cfg = load_config(_config_path(name))
    for variant, params in cfg["model_params"].items():
        try:
            model = make_model(variant, 3, 2, dict(params or {}))
        except NotImplementedError:
            continue
        assert model.n_rules_ >= 0


def test_smoke_covers_every_variant_and_trigger_quickly():
    cfg, specs = _runs("smoke")
    assert {s["variant"] for s in specs} == set(VARIANTS)
    assert {s["trigger"] for s in specs} == {"none", "adwin", "oracle", "random"}
    assert {(s["stream"], s["seed"], s["n"]) for s in specs} == {("sea_abrupt", 1, 1000)}


def test_mve_matches_the_protocol():
    cfg, specs = _runs("mve")
    assert {(s["stream"], s["n"]) for s in specs} == {("sea_abrupt", 10000)}
    assert sorted({s["seed"] for s in specs}) == [1, 2, 3, 4, 5]
    assert Counter((s["variant"], s["trigger"]) for s in specs) == {
        ("baseline", "none"): 5, ("R0", "adwin"): 5, ("R1", "adwin"): 5,
    }


def test_mve_all_is_the_mve_plus_r2_r3_r4():
    # Same runs as mve.yaml with the same settings (so they are reused, not recomputed),
    # plus R2, R3, R4 with ADWIN.
    _, mve = _runs("mve")
    _, mve_all = _runs("mve_all")
    keys = ["stream", "seed", "n", "scaling", "variant", "trigger",
            "stream_params", "model_params", "trigger_params"]
    as_set = lambda specs: {tuple(str(s[k]) for k in keys) for s in specs}  # noqa: E731
    assert as_set(mve) <= as_set(mve_all)
    extra = [s for s in mve_all if s["variant"] in ("R2", "R3", "R4")]
    assert len(mve_all) == len(mve) + len(extra) == 15 + 15
    assert {s["trigger"] for s in extra} == {"adwin"}


def test_full_matches_the_protocol():
    cfg, specs = _runs("full")
    # full.yaml is the M6/M8 design (740 runs) with the 7 original streams. Streams added later
    # (gaussian_*, 2026-12-01) belong to the reduced design of Phase 4, not to this file.
    original = {"sea_abrupt", "agrawal_abrupt", "agrawal_gradual", "sea_recurring",
                "rbf_incremental", "sea_none", "elec2"}
    assert original <= set(STREAM_NAMES)
    assert {s["stream"] for s in specs} == original
    assert sorted({s["seed"] for s in specs}) == list(range(1, 11))
    assert {s["variant"] for s in specs} == set(VARIANTS)
    with_points = {"sea_abrupt", "agrawal_abrupt", "agrawal_gradual", "sea_recurring"}
    for s in specs:
        if s["trigger"] in ("oracle", "random"):
            assert s["stream"] in with_points and s["variant"] not in ("baseline", "R0")
        if s["variant"] == "baseline":
            assert s["trigger"] == "none"
        assert s["n"] == (45312 if s["stream"] == "elec2" else 10000)
    # 7 streams x 10 seeds x (1 baseline + 5 adwin) + 4 streams x 10 seeds x 4 variants x 2 triggers
    assert len(specs) == 7 * 10 * 6 + 4 * 10 * 4 * 2


# ---- reduced final design (Phase 4, 2026-12-01) ---------------------------------------------
GAUSS = {"gaussian_shift_abrupt", "gaussian_shift_gradual", "gaussian_shift_recurring",
         "gaussian_abrupt"}


def test_full_v2_matches_the_phase4_design():
    cfg, specs = _runs("full_v2")
    assert cfg["scaling"] == "warmup" and not cfg["measure_memory"]
    by = Counter((s["stream"], s["variant"], s["trigger"]) for s in specs)
    for st in GAUSS | {"sea_abrupt", "agrawal_abrupt"}:
        assert by[(st, "baseline", "none")] == 10
        assert all(by[(st, v, "adwin")] == 10 for v in ["R0", "R1", "R2", "R3", "R4"])
    for st in GAUSS:                                 # oracle and random only on the Gaussian streams
        assert all(by[(st, v, t)] == 10 for v in ["R1", "R2", "R3", "R4"] for t in ["oracle", "random"])
    assert {s["stream"] for s in specs if s["trigger"] in ("oracle", "random")} == GAUSS
    assert by[("sea_none", "baseline", "none")] == 0 and by[("sea_none", "R3", "adwin")] == 10
    elec = [s for s in specs if s["stream"] == "elec2"]
    assert len(elec) == 6 and {s["seed"] for s in elec} == {1}     # the seed has no effect on elec2
    assert all(s["stream_params"] == {"drop_date": True} for s in elec)
    assert all("max_rules" not in s["model_params"] for s in specs)    # max_rules=5 (default)
    assert len(specs) == 6 * 6 * 10 + 4 * 8 * 10 + 5 * 10 + 6


@pytest.mark.parametrize("mr", [10, 20, 50])
def test_maxrules_configs_only_change_max_rules(mr):
    cfg, specs = _runs(f"full_v2_maxrules{mr}")
    assert all(s["model_params"]["max_rules"] == mr for s in specs)
    assert {s["trigger"] for s in specs} == {"adwin"}
    gs = {s["variant"] for s in specs if s["stream"] == "gaussian_shift_abrupt"}
    assert gs == (set() if mr == 50 else {"R0", "R1", "R2"})
    assert {s["variant"] for s in specs if s["stream"] in ("sea_abrupt", "agrawal_abrupt")} == {"R0"}


def test_global_reference_keeps_the_elec2_date():
    cfg, specs = _runs("full_v2_global")
    assert cfg["scaling"] == "global" and {s["variant"] for s in specs} == {"baseline"}
    elec = [s for s in specs if s["stream"] == "elec2"]
    assert len(elec) == 1 and elec[0]["stream_params"] == {"drop_date": False}


def test_per_stream_seeds_override_and_are_validated():
    cfg = {"name": "t", "scaling": "warmup", "n": 300, "seeds": [1, 2, 3],
           "streams": ["sea_none", {"name": "sea_abrupt", "seeds": [7]}],
           "arms": [{"variants": ["R0"], "triggers": ["adwin"]}],
           "measure_memory": False, "random_trigger_seed_offset": 1000,
           "stream_params": {}, "trigger_params": {}, "model_params": {"R0": {}}}
    seeds = Counter((s["stream"], s["seed"]) for s in expand_runs(cfg))
    assert seeds == {("sea_none", 1): 1, ("sea_none", 2): 1, ("sea_none", 3): 1, ("sea_abrupt", 7): 1}
    cfg["streams"] = [{"name": "sea_abrupt", "seeds": []}]
    with pytest.raises(ValueError, match="empty seeds"):
        expand_runs(cfg)
    cfg["streams"] = [{"name": "sea_abrupt", "seed": [7]}]
    with pytest.raises(ValueError, match="Bad stream entry"):
        expand_runs(cfg)
