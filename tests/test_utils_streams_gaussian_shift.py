"""gaussian_shift_* streams (Phase 2, 2026-12-01): the groups move at the drift."""

import numpy as np
import pytest

from src.utils.streams import (
    SHIFT_CENTRES_A,
    SHIFT_CENTRES_B,
    _resolve_params,
    gaussian_shift_concepts,
    make_stream,
)

N = 6000
NAMES = ["gaussian_shift_abrupt", "gaussian_shift_gradual", "gaussian_shift_recurring"]


def _rows(name, seed, n=N):
    return gaussian_shift_concepts(seed, n, _resolve_params(name, None))



def _scaled(raw):
    """Global min-max, as make_stream(..., "global") does."""
    return (raw - raw.min(0)) / (raw.max(0) - raw.min(0))


def _in_layout_b(X, y):
    da = np.linalg.norm(X - SHIFT_CENTRES_A[y], axis=1)
    db = np.linalg.norm(X - SHIFT_CENTRES_B[y], axis=1)
    return db < da


def test_new_groups_are_equidistant_from_both_old_groups():
    # The design argument: every B centre lies on the bisector of the two A centres, so rules on
    # the old groups cannot tell the new groups apart.
    for cb in SHIFT_CENTRES_B:
        d = np.linalg.norm(SHIFT_CENTRES_A - cb, axis=1)
        assert d[0] == pytest.approx(d[1])
        cheb = np.max(np.abs(SHIFT_CENTRES_A - cb), axis=1)   # the model uses Chebyshev distances
        assert cheb[0] == pytest.approx(cheb[1])
    # Same range per feature in both layouts (warm-up scaling on A keeps B inside [0, 1]).
    np.testing.assert_allclose(SHIFT_CENTRES_A.min(0), SHIFT_CENTRES_B.min(0))
    np.testing.assert_allclose(SHIFT_CENTRES_A.max(0), SHIFT_CENTRES_B.max(0))


def test_abrupt_moves_every_group_at_the_drift_point():
    s = make_stream("gaussian_shift_abrupt", 100, N, "global")
    X_a, X_b, y = _rows("gaussian_shift_abrupt", 100)
    d = N // 2
    assert s.drift_points == [d] and s.drift_type == "abrupt" and s.n_classes == 2
    np.testing.assert_array_equal(s.y, y)
    assert 0.45 < y.mean() < 0.55                           # balanced classes
    raw = np.vstack([X_a[:d], X_b[d:]])
    np.testing.assert_allclose(s.X, _scaled(raw))          # rows 0..d-1 from A, d.. from B
    # Sanity of the geometry (Gaussian tails may cross over, hence >= 99%, not 100%).
    assert _in_layout_b(raw[:d], y[:d]).mean() < 0.01
    assert _in_layout_b(raw[d:], y[d:]).mean() > 0.99


def test_old_concept_is_at_chance_on_the_new_groups():
    # Nearest-old-centre classifier (the best the old rules can do) on post-drift rows.
    _, X_b, y = _rows("gaussian_shift_abrupt", 101)
    pred = np.argmin(np.linalg.norm(X_b[:, None, :] - SHIFT_CENTRES_A[None], axis=2), axis=1)
    assert 0.4 < (pred == y).mean() < 0.6


def test_recurring_goes_back_to_layout_a():
    s = make_stream("gaussian_shift_recurring", 102, N, "global")
    X_a, X_b, y = _rows("gaussian_shift_recurring", 102)
    d1, d2 = N // 3, 2 * N // 3
    assert s.drift_points == [d1, d2] and s.drift_type == "recurring"
    raw = np.vstack([X_a[:d1], X_b[d1:d2], X_a[d2:]])
    np.testing.assert_allclose(s.X, _scaled(raw))


def test_gradual_mixes_layouts_only_around_the_drift_point():
    X_a, X_b, y = _rows("gaussian_shift_gradual", 103)
    s = make_stream("gaussian_shift_gradual", 103, N, "global")
    d, w = N // 2, 1000
    # Rebuild the layout choice with the same seeded coin flips and compare the rows.
    from src.utils.streams import gradual_probability
    rng = np.random.default_rng([103, 11])
    use_b = rng.random(N) < gradual_probability(N, d, w)
    assert not use_b[: d - 2 * w].any() and use_b[d + 2 * w:].all()
    assert use_b[d - 100: d + 100].any() and not use_b[d - 100: d + 100].all()
    np.testing.assert_allclose(s.X, _scaled(np.where(use_b[:, None], X_b, X_a)))


@pytest.mark.parametrize("name", NAMES)
def test_reproducible_and_warmup_keeps_new_groups_mostly_in_range(name):
    a = make_stream(name, 100, N, "warmup")
    b = make_stream(name, 100, N, "warmup")
    np.testing.assert_array_equal(a.X, b.X)
    assert not np.array_equal(a.X, make_stream(name, 101, N, "warmup").X)
    outside = ((a.X < 0) | (a.X > 1)).any(axis=1).mean()
    assert outside < 0.05                    # only Gaussian tails fall outside the warm-up range
