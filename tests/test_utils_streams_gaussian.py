"""Gaussian-cluster streams (Phase 2, 2026-12-01): drift position and a REAL concept change."""

import numpy as np
import pytest

from src.utils.streams import _resolve_params, gaussian_concepts, make_stream

N = 6000
NAMES = ["gaussian_abrupt", "gaussian_gradual", "gaussian_recurring"]


def _concepts(name, seed, n=N, params=None):
    return gaussian_concepts(seed, n, _resolve_params(name, params))


@pytest.mark.parametrize("seed", [100, 101, 102])
def test_concept_b_flips_whole_clusters_and_keeps_class_balance(seed):
    X, ya, yb, cluster = _concepts("gaussian_abrupt", seed, params={"n_clusters": 4})
    changed = ya != yb
    # With 4 clusters and flip_fraction 0.5, one cluster of each class flips: ~half the labels.
    assert 0.35 < changed.mean() < 0.65
    # Both concepts stay balanced, so the majority class cannot hide the drift.
    assert 0.4 < ya.mean() < 0.6 and 0.4 < yb.mean() < 0.6
    # A flip is per cluster: rows of the same cluster either all change or none does,
    # and exactly one cluster of each class flips.
    flipped = [c for c in range(4) if changed[cluster == c].all()]
    kept = [c for c in range(4) if not changed[cluster == c].any()]
    assert len(flipped) == 2 and len(kept) == 2
    assert sorted(c % 2 for c in flipped) == [0, 1]


def test_abrupt_drift_point_and_labels():
    s = make_stream("gaussian_abrupt", 100, N, "global")
    _, ya, yb, _ = _concepts("gaussian_abrupt", 100)
    d = N // 2
    assert s.drift_points == [d] and s.drift_type == "abrupt"
    np.testing.assert_array_equal(s.y[:d], ya[:d])     # concept A up to d-1
    np.testing.assert_array_equal(s.y[d:], yb[d:])     # concept B from row d on
    assert (s.y[d:] != ya[d:]).mean() > 0.35            # the change is real


def test_recurring_goes_back_to_concept_a():
    s = make_stream("gaussian_recurring", 101, N, "global")
    _, ya, yb, _ = _concepts("gaussian_recurring", 101)
    d1, d2 = N // 3, 2 * N // 3
    assert s.drift_points == [d1, d2] and s.drift_type == "recurring"
    np.testing.assert_array_equal(s.y[:d1], ya[:d1])
    np.testing.assert_array_equal(s.y[d1:d2], yb[d1:d2])
    np.testing.assert_array_equal(s.y[d2:], ya[d2:])


def test_gradual_mixes_concepts_only_around_the_drift_point():
    s = make_stream("gaussian_gradual", 102, N, "global")
    _, ya, yb, _ = _concepts("gaussian_gradual", 102)
    d, w = N // 2, 1000
    assert s.drift_points == [d] and s.drift_type == "gradual"
    np.testing.assert_array_equal(s.y[: d - 2 * w], ya[: d - 2 * w])   # still pure concept A
    np.testing.assert_array_equal(s.y[d + 2 * w:], yb[d + 2 * w:])     # already pure concept B
    mid = slice(d - 100, d + 100)
    from_b = (s.y[mid] == yb[mid]) & (ya[mid] != yb[mid])
    from_a = (s.y[mid] == ya[mid]) & (ya[mid] != yb[mid])
    assert from_a.any() and from_b.any()                                # both concepts in the middle


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_stream_and_features_do_not_drift(name):
    a = make_stream(name, 100, N, "warmup")
    b = make_stream(name, 100, N, "warmup")
    c = make_stream(name, 101, N, "warmup")
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.y, b.y)
    assert not np.array_equal(a.X, c.X)
    # P(x) is the same in every variant with the same seed: only P(y|x) changes.
    np.testing.assert_array_equal(a.X, make_stream("gaussian_abrupt", 100, N, "warmup").X)


def test_centres_are_separated_and_bad_parameters_fail():
    X, _, _, cluster = _concepts("gaussian_abrupt", 100)
    assert X.shape == (N, 2) and set(np.unique(cluster)) == {0, 1}     # default: 2 groups
    _, _, _, c4 = _concepts("gaussian_abrupt", 100, params={"n_clusters": 4})
    assert set(np.unique(c4)) == {0, 1, 2, 3}
    with pytest.raises(ValueError, match="even"):
        make_stream("gaussian_abrupt", 100, 100, "global", params={"n_clusters": 3})
    with pytest.raises(ValueError, match="flip_fraction"):
        make_stream("gaussian_abrupt", 100, 100, "global", params={"flip_fraction": 0})
    with pytest.raises(ValueError, match="min_separation"):
        make_stream("gaussian_abrupt", 100, 100, "global", params={"min_separation": 5.0})


def test_two_clusters_drift_swaps_the_two_classes():
    # With n_clusters=2 there is one cluster per class, so flipping "one cluster of each class"
    # swaps every label: P(x) and the class balance stay, P(y|x) is inverted everywhere.
    s = make_stream("gaussian_abrupt", 100, N, "warmup", params={"n_clusters": 2})
    _, ya, yb, cluster = gaussian_concepts(100, N, _resolve_params("gaussian_abrupt", {"n_clusters": 2}))
    assert set(np.unique(cluster)) == {0, 1}
    np.testing.assert_array_equal(yb, 1 - ya)
    d = N // 2
    np.testing.assert_array_equal(s.y[:d], ya[:d])
    np.testing.assert_array_equal(s.y[d:], 1 - ya[d:])
