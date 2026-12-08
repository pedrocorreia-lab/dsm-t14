"""Triggers: none, adwin, oracle, random."""

import numpy as np
import pytest

from src.utils.triggers import TRIGGER_NAMES, make_trigger


def _firings(trigger, errors):
    return [t for t, e in enumerate(errors) if trigger.update(int(e), t)]


def _error_stream(seed, n_before=1500, n_after=1500, p_before=0.1, p_after=0.6):
    """0/1 errors whose rate jumps at n_before (what a drift looks like to a detector)."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.random(n_before) < p_before, rng.random(n_after) < p_after]).astype(int)


def test_names_and_none():
    for name in TRIGGER_NAMES:
        kwargs = {"drift_points": [5], "n": 10, "n_firings": 1, "seed": 0}
        assert make_trigger(name, **kwargs).name == name
    assert _firings(make_trigger("none"), [1] * 500) == []


def test_adwin_fires_after_an_error_jump_and_not_before():
    fired = _firings(make_trigger("adwin", {"delta": 0.002}), _error_stream(seed=0))
    assert fired, "ADWIN never fired on an error rate jump from 0.1 to 0.6"
    assert fired[0] >= 1500          # no alarm while the error rate is stable
    assert fired[0] < 1500 + 300     # detected soon after the jump


def test_adwin_is_quiet_on_a_stable_error_rate():
    errors = (np.random.default_rng(1).random(5000) < 0.2).astype(int)
    assert len(_firings(make_trigger("adwin"), errors)) <= 1


def test_adwin_is_deterministic():
    errors = _error_stream(seed=3)
    assert _firings(make_trigger("adwin"), errors) == _firings(make_trigger("adwin"), errors)


def test_adwin_rejects_bad_input():
    with pytest.raises(ValueError, match="0 or 1"):
        make_trigger("adwin").update(2, 0)
    with pytest.raises(ValueError, match="delta"):
        make_trigger("adwin", {"delta": 0})


def test_oracle_fires_at_drift_points_with_optional_delay():
    errors = [0] * 100
    assert _firings(make_trigger("oracle", drift_points=[30, 60]), errors) == [30, 60]
    delayed = make_trigger("oracle", {"delay": 5}, drift_points=[30, 60])
    assert _firings(delayed, errors) == [35, 65]
    with pytest.raises(ValueError, match="drift points"):
        make_trigger("oracle", drift_points=[])


def test_oracle_past_the_end_of_the_stream_fails_loudly():
    # Review of PR #3: with drift point + delay >= n the oracle used to never fire, silently.
    assert _firings(make_trigger("oracle", {"delay": 9}, drift_points=[90], n=100), [0] * 100) == [99]
    with pytest.raises(ValueError, match=r"past the end of the stream \(n=100\)"):
        make_trigger("oracle", {"delay": 10}, drift_points=[90], n=100)


@pytest.mark.parametrize("k", [0, 1, 7, 50])
def test_random_fires_exactly_the_requested_number_of_times(k):
    n = 1000
    trig = make_trigger("random", n=n, n_firings=k, seed=11)
    fired = _firings(trig, [0] * n)
    assert len(fired) == k
    assert all(0 <= t < n for t in fired)


def test_random_is_seeded():
    def run(seed):
        return _firings(make_trigger("random", n=1000, n_firings=10, seed=seed), [0] * 1000)

    assert run(1) == run(1)
    assert run(1) != run(2)


def test_random_ignores_the_error():
    a = _firings(make_trigger("random", n=200, n_firings=5, seed=4), [0] * 200)
    b = _firings(make_trigger("random", n=200, n_firings=5, seed=4), [1] * 200)
    assert a == b


def test_bad_arguments_fail_loudly():
    with pytest.raises(ValueError, match="Unknown trigger"):
        make_trigger("ddm")
    with pytest.raises(ValueError, match="Unknown parameter"):
        make_trigger("adwin", {"dleta": 0.01})
    with pytest.raises(ValueError, match="needs"):
        make_trigger("random", n=100, seed=1)          # n_firings missing
    with pytest.raises(ValueError, match="n_firings"):
        make_trigger("random", n=10, n_firings=11, seed=1)
