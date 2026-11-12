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
