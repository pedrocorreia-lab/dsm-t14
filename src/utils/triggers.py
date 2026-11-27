"""Triggers: they decide at which steps the runner calls ``model.on_drift(t)`` (WS-B).

All of them follow the ``Trigger`` contract (src/contracts.py): ``update(error, t)`` is
called once per step, AFTER the model learned sample t, with the 0/1 error of the
prediction made at step t. It returns True to fire at step t.

  adwin   the real detector: river's ADWIN fed with the 0/1 error stream.
  oracle  fires exactly at the known drift points (optionally some steps later).
          Upper bound: what a response can do with a perfect detector.
  random  fires a given number of times at random positions. Control: if a response helps
          just as much when fired at random, the benefit does not come from detecting drift.
  none    never fires.
"""

from __future__ import annotations

import numpy as np
from river import drift

TRIGGER_NAMES = ["adwin", "oracle", "random", "none"]

# Defaults of each trigger; overridable from the experiment config (unknown keys rejected).
# adwin.delta is river's default; the final value is fixed in the config at M6.
TRIGGER_DEFAULTS: dict[str, dict] = {
    "adwin": {"delta": 0.002},
    "oracle": {"delay": 0},
    "random": {},
    "none": {},
}


class NoneTrigger:
    """Never fires."""

    name = "none"

    def update(self, error: int, t: int) -> bool:
        return False


class AdwinTrigger:
    """ADWIN (Bifet & Gavalda, 2007, "Learning from time-changing data with adaptive
    windowing") over the 0/1 prediction error.

    ADWIN keeps a window of recent errors and signals a change when two sub-windows have
    means that differ by more than a bound controlled by ``delta`` (smaller delta = fewer
    false alarms, slower detection). After a detection ADWIN itself drops the old part of
    its window, so we do not need to reset it.
    """

    name = "adwin"

    def __init__(self, delta: float = 0.002):
        if not 0 < delta < 1:
            raise ValueError(f"ADWIN delta must be in (0, 1), got {delta}")
        self.delta = float(delta)
        self._adwin = drift.ADWIN(delta=self.delta)

    def update(self, error: int, t: int) -> bool:
        if error not in (0, 1):
            raise ValueError(f"error must be 0 or 1, got {error!r} at t={t}")
        self._adwin.update(error)
        return bool(self._adwin.drift_detected)


class OracleTrigger:
    """Fires at the true drift points of the stream, ``delay`` steps later if delay > 0.

    It ignores the error: it "knows" the drift points, which only exist for synthetic streams.
    """

    name = "oracle"

    def __init__(self, drift_points: list[int], delay: int = 0, n: int | None = None):
        if not drift_points:
            raise ValueError("The oracle trigger needs a stream with known drift points")
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.fire_at = {int(d) + int(delay) for d in drift_points}
        # n = stream length, when known (the runner always gives it). A firing step at or
        # after n would never be reached, so the oracle would silently fire less often than
        # there are drifts. Fail loudly instead (CLAUDE.md rule 8).
        if n is not None:
            late = sorted(s for s in self.fire_at if s >= n)
            if late:
                raise ValueError(
                    f"Oracle firing step(s) {late} (drift point + delay {delay}) are past the "
                    f"end of the stream (n={n}); reduce the delay"
                )

    def update(self, error: int, t: int) -> bool:
        return t in self.fire_at


class RandomTrigger:
    """Fires exactly ``n_firings`` times at distinct random steps in 0..n-1.

    The positions are drawn once, at construction, from a generator with an explicit seed,
    so the same (n_firings, n, seed) always gives the same firing steps.
    """

    name = "random"

    def __init__(self, n_firings: int, n: int, seed: int):
        if n_firings < 0 or n_firings > n:
            raise ValueError(f"n_firings={n_firings} must be in 0..n (n={n})")
        rng = np.random.default_rng(seed)
        # replace=False: all positions are different, so the count is exact.
        self.fire_at = {int(t) for t in rng.choice(n, size=n_firings, replace=False)}

    def update(self, error: int, t: int) -> bool:
        return t in self.fire_at


def make_trigger(
    name: str,
    params: dict | None = None,
    *,
    drift_points: list[int] | None = None,
    n: int | None = None,
    n_firings: int | None = None,
    seed: int | None = None,
):
    """Build a trigger.

    params:        overrides of TRIGGER_DEFAULTS[name] (adwin: delta; oracle: delay).
    drift_points:  required by "oracle" (from StreamData.drift_points).
    n, n_firings, seed: required by "random" (stream length, how many times to fire, seed).
                   n is optional for "oracle": if given, firing steps past the end fail.
                   The runner sets n_firings to the number of ADWIN alarms of the R0 run on
                   the same stream and seed.
    """
    if name not in TRIGGER_NAMES:
        raise ValueError(f"Unknown trigger {name!r}; expected one of {TRIGGER_NAMES}")
    params = dict(params or {})
    unknown = sorted(set(params) - set(TRIGGER_DEFAULTS[name]))
    if unknown:
        raise ValueError(f"Unknown parameter(s) {unknown} for trigger {name!r}")
    p = {**TRIGGER_DEFAULTS[name], **params}

    if name == "none":
        return NoneTrigger()
    if name == "adwin":
        return AdwinTrigger(delta=p["delta"])
    if name == "oracle":
        return OracleTrigger(drift_points or [], delay=int(p["delay"]), n=n)
    # name == "random": no silent defaults, every ingredient must be given explicitly.
    missing = [k for k, v in {"n": n, "n_firings": n_firings, "seed": seed}.items() if v is None]
    if missing:
        raise ValueError(f"The random trigger needs {missing}")
    return RandomTrigger(n_firings=int(n_firings), n=int(n), seed=int(seed))
