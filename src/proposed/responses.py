"""Structural responses to a drift alarm (R0-R4).

A response is a small strategy object owned by ``InstrumentedSafe``. The model calls it at
three fixed points, and a response overrides only the ones it needs:

    on_drift(model, t)           right after the alarm at step t (prune, reset, recalibrate...)
    select_cap_victim(model, t)  when the rule base exceeds max_rules: which rule is deleted
    after_learn(model, x, t)     at the end of every learn_one (e.g. to keep a buffer)

With the defaults below nothing changes with respect to the original model, which is what
makes R0 ("detector only") exactly equivalent to the baseline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # imported only for type hints, avoids a circular import at runtime
    from src.proposed.instrumented import InstrumentedSafe


class Response:
    """Base class: behaves exactly like the original model at all three hook points."""

    name = "base"

    def on_drift(self, model: "InstrumentedSafe", t: int) -> None:
        """Called once per alarm, after the model logged the ``drift_response`` event."""
        return None

    def select_cap_victim(self, model: "InstrumentedSafe", t: int) -> int:
        """Index (in ``model.rules``) of the rule to delete when max_rules is exceeded.

        Default = the original rule: the lowest ``support``. ``np.argmin`` returns the FIRST
        minimum, so on a tie the oldest rule in the list is deleted, exactly as in the
        baseline's ``_create_rule``.
        """
        supports = np.array([r.support for r in model.rules], dtype=int)
        return int(np.argmin(supports))

    def after_learn(self, model: "InstrumentedSafe", x: np.ndarray, t: int) -> None:
        """Called at the end of every ``learn_one``; x is the sample just learned."""
        return None


class NoResponse(Response):
    """R0, detector only: alarms are logged by the model but the rule base is not touched."""

    name = "R0"


def _check_positive_int(name: str, value) -> int:
    """Response parameters are counts of samples or rules: integers >= 1, or fail loudly."""
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


class ProtectResponse(Response):
    """R1, protect new rules: for G samples after an alarm, rules created after the alarm
    cannot be deleted by the max_rules cap.

    Why: in the baseline a new rule has support 1, so when the rule base is full the cap
    usually deletes that same new rule and the model cannot build structure for the new
    concept. R1 makes the cap delete an OLD rule instead while the grace window is open.

    Window. An alarm at step t opens the window (t, t + G]. A rule is protected while
    ``now <= t + G`` if it was born after t (``born_t > t``). If another alarm arrives while
    the window is still open, the window is extended to (first alarm, new alarm + G], so the
    rules created since the first alarm stay protected. When the window closes nothing is
    deleted: the rules simply compete by support again, as in the baseline.

    Victim. Lowest ``support`` among the unprotected rules (first minimum, same tie-break
    as the baseline). If every rule is protected there is nobody else to delete, so the
    original rule applies (lowest support among all rules).
    """

    name = "R1"

    def __init__(self, grace_period: int = 500):
        self.grace_period = _check_positive_int("grace_period", grace_period)
        self.window_start: int | None = None  # step of the alarm that opened the window
        self.window_end: int = -1             # last step at which protection applies

    def on_drift(self, model: "InstrumentedSafe", t: int) -> None:
        if self.window_start is None or t > self.window_end:
            self.window_start = t             # no open window: this alarm opens a new one
        self.window_end = t + self.grace_period

    def is_protected(self, rule, now: int) -> bool:
        if self.window_start is None or now > self.window_end:
            return False
        return rule.born_t > self.window_start

    def select_cap_victim(self, model: "InstrumentedSafe", t: int) -> int:
        candidates = [i for i, r in enumerate(model.rules) if not self.is_protected(r, t)]
        if not candidates:
            return super().select_cap_victim(model, t)
        supports = np.array([model.rules[i].support for i in candidates], dtype=int)
        return candidates[int(np.argmin(supports))]
