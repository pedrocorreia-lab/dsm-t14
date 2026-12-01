"""Streams: drift points, reproducibility, scaling and REAL concept change."""

import numpy as np
import pytest
from river.datasets import Elec2

from src.contracts import DRIFT_TYPES, StreamData
from src.utils.streams import STREAM_NAMES, gradual_probability, make_stream

N = 6000
SYNTHETIC = [s for s in STREAM_NAMES if s != "elec2"]


@pytest.mark.parametrize("name", SYNTHETIC)
def test_shape_labels_and_contract(name):
    s = make_stream(name, seed=3, n=N, scaling="global")
    assert isinstance(s, StreamData)
    assert s.name == name and s.seed == 3
    assert s.X.shape[0] == N and s.y.shape == (N,)
    assert s.X.dtype == float and np.issubdtype(s.y.dtype, np.integer)
    assert set(np.unique(s.y)) == {0, 1} and s.n_classes == 2
    assert s.drift_type in DRIFT_TYPES
    assert np.isfinite(s.X).all()
    # Global min-max puts every feature in [0, 1].
    assert s.X.min() >= 0.0 and s.X.max() <= 1.0


def test_drift_points_match_construction():
    expected = {
        "sea_abrupt": ([N // 2], "abrupt"),
        "agrawal_abrupt": ([N // 2], "abrupt"),
        "agrawal_gradual": ([N // 2], "gradual"),
        "sea_recurring": ([N // 3, 2 * N // 3], "recurring"),
        "sea_none": ([], "none"),
        "rbf_incremental": ([], "incremental"),
        "blobs_swap": ([N // 2], "abrupt"),
        "blobs_gradual": ([N // 2], "gradual"),
        "blobs_recurring": ([N // 3, 2 * N // 3], "recurring"),
        "blobs_none": ([], "none"),
    }
    for name, (points, kind) in expected.items():
        s = make_stream(name, seed=1, n=N, scaling="global")
        assert s.drift_points == points, name
        assert s.drift_type == kind, name


@pytest.mark.parametrize("name", SYNTHETIC)
def test_same_seed_same_stream_different_seed_different_stream(name):
    a = make_stream(name, seed=5, n=2000, scaling="global")
    b = make_stream(name, seed=5, n=2000, scaling="global")
    c = make_stream(name, seed=6, n=2000, scaling="global")
    assert np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y)
    assert not np.array_equal(a.X, c.X)


# ---- real concept change -------------------------------------------------------------
# The drift streams share their feature sequence with a no-drift "control" stream built
# with the same seed and concept A everywhere. So we can compare labels row by row:
# before the drift they must be identical, after it a clear share of them must differ.

def _control(name, seed):
    """The no-drift SEA stream with the same seed (concept A on every row)."""
    assert name.startswith("sea")
    return make_stream("sea_none", seed=seed, n=N, scaling="global")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sea_abrupt_changes_the_concept_at_the_drift_point(seed):
    s = make_stream("sea_abrupt", seed=seed, n=N, scaling="global")
    ctrl = _control("sea_abrupt", seed)
    d = s.drift_points[0]
    assert np.array_equal(s.X, ctrl.X)                 # same inputs: P(x) is unchanged
    assert np.array_equal(s.y[:d], ctrl.y[:d])         # same concept before the drift
    disagreement = np.mean(s.y[d:] != ctrl.y[d:])
    assert disagreement > 0.05                         # SEA 0 -> 2 changes about 7.5% of labels


def test_sea_stronger_pair_can_be_requested():
    params = {"variant_a": 2, "variant_b": 3}
    s = make_stream("sea_abrupt", seed=1, n=N, scaling="global", params=params)
    ctrl = make_stream("sea_none", seed=1, n=N, scaling="global", params={"variant_a": 2})
    d = s.drift_points[0]
    assert np.array_equal(s.y[:d], ctrl.y[:d])
    assert np.mean(s.y[d:] != ctrl.y[d:]) > 0.15       # about 21%


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sea_recurring_goes_back_to_the_first_concept(seed):
    s = make_stream("sea_recurring", seed=seed, n=N, scaling="global")
    ctrl = _control("sea_recurring", seed)
    d1, d2 = s.drift_points
    assert np.array_equal(s.X, ctrl.X)
    assert np.array_equal(s.y[:d1], ctrl.y[:d1])       # concept A
    assert np.mean(s.y[d1:d2] != ctrl.y[d1:d2]) > 0.05  # concept B
    assert np.array_equal(s.y[d2:], ctrl.y[d2:])       # concept A again


def _agrawal_pair(name, seed, **extra):
    """(drift stream A|B, the same rows labelled the other way round, B|A)."""
    s = make_stream(name, seed=seed, n=N, scaling="global", params=extra or None)
    # Swapping the two functions gives the "other" labelling of the very same rows.
    swapped = make_stream(
        name, seed=seed, n=N, scaling="global",
        params={"function_a": 2, "function_b": 0, **extra},
    )
    return s, swapped


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_agrawal_abrupt_changes_the_concept_at_the_drift_point(seed):
    s, swapped = _agrawal_pair("agrawal_abrupt", seed)
    d = s.drift_points[0]
    assert np.array_equal(s.X, swapped.X)
    # s is A|B and swapped is B|A: on each side they are labelled by different concepts.
    # A-labels of the first half (from s) vs B-labels of the first half (from swapped):
    concept_gap_first_half = np.mean(s.y[:d] != swapped.y[:d])
    concept_gap_second_half = np.mean(s.y[d:] != swapped.y[d:])
    assert concept_gap_first_half > 0.3 and concept_gap_second_half > 0.3
    # The class prior changes too (about 0.67 -> 0.53), another sign the concept is different.
    assert abs(s.y[:d].mean() - s.y[d:].mean()) > 0.05


def test_agrawal_gradual_mixes_concepts_only_around_the_drift_point():
    width = 1000
    s = make_stream("agrawal_gradual", seed=1, n=N, scaling="global")
    abrupt = make_stream("agrawal_abrupt", seed=1, n=N, scaling="global")
    d = s.drift_points[0]
    assert np.array_equal(s.X, abrupt.X)
    differs = s.y != abrupt.y
    # Far from the centre (more than 2 widths) the gradual and abrupt streams are identical ...
    assert not differs[: d - 2 * width].any()
    assert not differs[d + 2 * width:].any()
    # ... and inside the transition some rows still carry the "other" concept.
    assert differs[d - width: d + width].sum() > 20


def test_gradual_probability_is_a_safe_sigmoid():
    p = gradual_probability(20000, position=10000, width=1)  # would overflow in river
    assert p[0] == pytest.approx(0.0) and p[-1] == pytest.approx(1.0)
    assert p[10000] == pytest.approx(0.5)
    assert np.all(np.diff(p) >= 0)
    with pytest.raises(ValueError):
        gradual_probability(10, 5, 0)


def test_rbf_incremental_really_drifts():
    s = make_stream("rbf_incremental", seed=1, n=N, scaling="global")
    # A much slower drift, same seeds: the samples must come out different, because the
    # moving centroids are in different places.
    slow = make_stream(
        "rbf_incremental", seed=1, n=N, scaling="global", params={"change_speed": 1e-7}
    )
    assert not np.array_equal(s.X, slow.X)
    with pytest.raises(ValueError, match="change_speed > 0"):
        make_stream("rbf_incremental", seed=1, n=100, scaling="global", params={"change_speed": 0.0})


def test_identical_concepts_are_rejected():
    # The upstream mistake (a "drift" between two equal concepts) must fail loudly.
    with pytest.raises(ValueError, match="identical"):
        make_stream("sea_abrupt", 1, 100, "global", params={"variant_a": 1, "variant_b": 1})
    with pytest.raises(ValueError, match="identical"):
        make_stream("agrawal_abrupt", 1, 100, "global", params={"function_a": 3, "function_b": 3})


# ---- scaling -------------------------------------------------------------------------
def test_warmup_scaling_uses_only_the_first_rows():
    warm = 300
    a = make_stream("sea_abrupt", 1, 2000, "warmup", params={"warmup_n": warm})
    g = make_stream("sea_abrupt", 1, 2000, "global")
    # Inside the warm-up prefix every feature is in [0, 1] and touches both ends.
    assert np.allclose(a.X[:warm].min(axis=0), 0.0) and np.allclose(a.X[:warm].max(axis=0), 1.0)
    # Later rows can leave [0, 1]: nothing was clipped and no future min/max was used.
    assert a.X.max() > 1.0 or a.X.min() < 0.0
    assert np.array_equal(a.y, g.y)  # scaling never touches the labels

    # The prefix must not depend on what comes after it: a longer stream, same prefix.
    longer = make_stream("sea_none", 1, 4000, "warmup", params={"warmup_n": warm})
    shorter = make_stream("sea_none", 1, 2000, "warmup", params={"warmup_n": warm})
    assert np.array_equal(longer.X[:2000], shorter.X)


def test_global_scaling_depends_on_the_whole_stream():
    g = make_stream("sea_none", 1, 2000, "global")
    assert np.allclose(g.X.min(axis=0), 0.0) and np.allclose(g.X.max(axis=0), 1.0)


# ---- loud failures -------------------------------------------------------------------
def test_bad_arguments_fail_loudly():
    with pytest.raises(ValueError, match="Unknown stream"):
        make_stream("sea_abruptt", 1, 100, "global")
    with pytest.raises(ValueError, match="Unknown scaling"):
        make_stream("sea_none", 1, 100, "zscore")
    with pytest.raises(ValueError, match="Unknown parameter"):
        make_stream("sea_none", 1, 100, "global", params={"variant_b": 2})
    with pytest.raises(ValueError, match="warmup_n"):
        make_stream("sea_none", 1, 100, "warmup", params={"warmup_n": 500})
    with pytest.raises(ValueError, match="n must be"):
        make_stream("sea_none", 1, 0, "global")


# ---- real data -----------------------------------------------------------------------
@pytest.mark.skipif(
    not Elec2().is_downloaded,
    reason="Elec2 is not on this machine yet (river downloads it on first use)",
)
def test_elec2():
    s = make_stream("elec2", seed=1, n=5000, scaling="global")
    assert s.X.shape == (5000, 8) and set(np.unique(s.y)) == {0, 1}
    assert s.drift_points == [] and s.drift_type == "unknown"
    with pytest.raises(ValueError, match="only has"):
        make_stream("elec2", seed=1, n=50000, scaling="global")


# ---- blobs: the "learnable" streams ---------------------------------------------------
def _blob_family(seed, **params):
    return {
        name: make_stream(name, seed=seed, n=N, scaling="global", params=params or None)
        for name in ["blobs_none", "blobs_swap", "blobs_gradual", "blobs_recurring"]
    }


@pytest.mark.parametrize("seed", [1, 2])
def test_blobs_share_features_and_only_the_labels_change(seed):
    fam = _blob_family(seed)
    ref = fam["blobs_none"]
    for s in fam.values():
        assert np.array_equal(s.X, ref.X)      # P(x) is the same in every blobs stream

    d = N // 2
    swap = fam["blobs_swap"]
    assert np.array_equal(swap.y[:d], ref.y[:d])          # concept A before the drift
    assert np.array_equal(swap.y[d:], 1 - ref.y[d:])      # every label flipped after it

    d1, d2 = fam["blobs_recurring"].drift_points
    rec = fam["blobs_recurring"]
    assert np.array_equal(rec.y[:d1], ref.y[:d1])
    assert np.array_equal(rec.y[d1:d2], 1 - ref.y[d1:d2])
    assert np.array_equal(rec.y[d2:], ref.y[d2:])


def test_blobs_gradual_switches_around_the_centre_only():
    fam = _blob_family(1)
    flipped = fam["blobs_gradual"].y != fam["blobs_none"].y
    d, width = N // 2, 1000
    assert not flipped[: d - 2 * width].any()          # far before: concept A
    assert flipped[d + 2 * width:].all()               # far after: concept B
    middle = flipped[d - width: d + width].mean()
    assert 0.3 < middle < 0.7                          # a real mix inside the transition


def test_blobs_classes_are_separated_and_balanced():
    s = make_stream("blobs_none", seed=1, n=N, scaling="global")
    # In concept A the class is given by which side of the diagonal x0 + x1 = 1 the point is
    # (after min-max the two centres stay on opposite sides): a learnable concept.
    side = (s.X.sum(axis=1) > 1.0).astype(int)
    assert np.mean(side == s.y) > 0.99
    assert 0.45 < s.y.mean() < 0.55


def test_blobs_sd_controls_the_spread_and_must_be_positive():
    tight = make_stream("blobs_none", 1, 2000, "global", params={"sd": 0.01})
    wide = make_stream("blobs_none", 1, 2000, "global", params={"sd": 0.2})
    assert np.array_equal(tight.y, wide.y)  # same seed -> same classes, only the spread differs

    def spread(s):  # mean within-class standard deviation, in scaled units
        return np.mean([s.X[s.y == c].std(axis=0).mean() for c in (0, 1)])

    assert spread(tight) < spread(wide)
    with pytest.raises(ValueError, match="sd > 0"):
        make_stream("blobs_swap", 1, 100, "global", params={"sd": 0})
