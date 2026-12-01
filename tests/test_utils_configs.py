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


def _runs(name):
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    return cfg, expand_runs(cfg)


@pytest.mark.parametrize("name", ["smoke", "mve", "mve_all", "full"])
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


@pytest.mark.parametrize("name", ["smoke", "mve", "mve_all", "full"])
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
