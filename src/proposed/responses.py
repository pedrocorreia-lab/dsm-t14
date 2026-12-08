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

from collections import deque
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


class PruneResponse(Response):
    """R2, prune stale rules: at an alarm, delete the rules that were not activated in the
    last W samples; then, for G samples, the cap deletes the stalest rule instead of the
    least supported one.

    Why: in the baseline ``support`` never decays, so a rule that was useful long ago keeps
    a high support and can never lose its place to a rule of the new concept.

    Stale. At an alarm at step t the last W samples are t-W+1 .. t, so a rule is stale if
    ``last_active_t <= t - W`` ("activated" = created or winner, see instrumented.py).
    At least one rule always stays: if all are stale, the most recently active one is kept
    (tie: higher support, then lower position in the list).

    Cap during the grace window (t, t + G]. Victim = oldest ``last_active_t`` (tie: lower
    support, then lower position). A rule being created has last_active_t = now, so it is
    not the victim unless it is the only choice. After the window: the baseline rule.
    """

    name = "R2"

    def __init__(self, prune_window: int = 500, grace_period: int = 500):
        self.prune_window = _check_positive_int("prune_window", prune_window)
        self.grace_period = _check_positive_int("grace_period", grace_period)
        self.window_end: int = -1

    def on_drift(self, model: "InstrumentedSafe", t: int) -> None:
        self.window_end = t + self.grace_period
        stale = [i for i, r in enumerate(model.rules) if r.last_active_t <= t - self.prune_window]
        if stale and len(stale) == model.n_rules_:
            # Everything is stale: keep the most recently active rule.
            keep = max(stale, key=lambda i: (model.rules[i].last_active_t, model.rules[i].support, -i))
            stale.remove(keep)
        model.remove_rules(stale, "prune", t)

    def select_cap_victim(self, model: "InstrumentedSafe", t: int) -> int:
        if t > self.window_end:
            return super().select_cap_victim(model, t)
        return min(
            range(model.n_rules_),
            key=lambda i: (model.rules[i].last_active_t, model.rules[i].support, i),
        )


class RecalibrateResponse(Response):
    """R3, recalibrate the rule-creation criterion: at an alarm, re-estimate
    ``global_mean``, ``global_X2`` and ``K`` from the last B samples only.

    Why: the baseline decides whether to create a rule from the distance of x to
    ``global_mean`` and from ``SIGMAg`` (a spread computed from ``global_X2``). Both are
    cumulative averages since sample 1, so after a drift they still describe mostly the
    old concept, and with a large K each new sample moves them very little.

    The response keeps its own buffer of the last B inputs (x only, no labels). At an
    alarm: global_mean = mean of the buffer, global_X2 = mean of ||x||^2 over the buffer,
    K = number of buffered samples. Setting K to that number also means the statistics
    adapt fast again afterwards (each new sample weighs 1/K). The rules are not touched.

    If the buffer is empty (alarm before any learn_one) nothing is done: K must never be
    set to 0, because the baseline treats K == 0 as "first sample" and would restart.

    Side effect to know: the baseline refreshes the feature weights when K % 50 == 0, so
    after a recalibration the refresh happens at different steps than before.
    """

    name = "R3"

    def __init__(self, recal_buffer: int = 200):
        self.recal_buffer = _check_positive_int("recal_buffer", recal_buffer)
        self.buffer: deque[np.ndarray] = deque(maxlen=self.recal_buffer)

    def after_learn(self, model: "InstrumentedSafe", x: np.ndarray, t: int) -> None:
        self.buffer.append(np.array(x, dtype=float))  # a copy; old samples drop out by maxlen

    def on_drift(self, model: "InstrumentedSafe", t: int) -> None:
        if len(self.buffer) == 0:
            return
        X = np.stack(self.buffer, axis=0)
        model.global_mean = X.mean(axis=0)
        model.global_X2 = float(np.mean(np.sum(X**2, axis=1)))
        model.K = int(X.shape[0])
        model._log(t, "recalibrate")


class PartialResetResponse(Response):
    """R4, partial reset: at an alarm, keep only the k rules with the highest
    ``decayed_support`` and delete the others.

    ``decayed_support`` (support with exponential forgetting, see instrumented.py) is used
    instead of ``support`` so that the survivors are the rules that were winning RECENTLY,
    not the ones that accumulated support long ago. Tie: lower position in the list is
    kept. With k or fewer rules nothing is deleted. The cap keeps the baseline rule.
    """

    name = "R4"

    def __init__(self, reset_keep_k: int = 2):
        self.reset_keep_k = _check_positive_int("reset_keep_k", reset_keep_k)

    def on_drift(self, model: "InstrumentedSafe", t: int) -> None:
        if model.n_rules_ <= self.reset_keep_k:
            return
        ranked = sorted(range(model.n_rules_), key=lambda i: (-model.rules[i].decayed_support, i))
        model.remove_rules(ranked[self.reset_keep_k:], "reset_remove", t)
