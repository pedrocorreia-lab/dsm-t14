"""Contracts between the three workstreams (WS-A model, WS-B runner, WS-C analysis).

This file is the authoritative statement of the interfaces between the modules (the results
layout is described in the README). Do NOT change it on your own: a change needs group
agreement and one dedicated commit.

Test-then-train (prequential) order
-----------------------------------
Every sample is used first to TEST the model and only afterwards to TRAIN it. At step t the
runner (WS-B) does exactly this, in this order:

    1. y_hat = model.predict_one(x_t)        # the model has never seen (x_t, y_t)
    2. error = int(y_hat != y_t)             # record the prediction and the error
    3. model.learn_one(x_t, y_t)             # only now may the model use the label
    4. fired = trigger.update(error, t)      # the drift detector sees the error of step t
    5. if fired: model.on_drift(t)           # structural response, right after learn_one

Nothing may use y_t, or any later sample, before the prediction for x_t has been recorded.
Breaking this order makes the reported accuracy optimistic and invalidates the experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

# Columns of events.csv, and keys of every dict appended to StreamModel.events.
EVENT_COLUMNS = ["t", "event", "rule_id", "rule_age", "rule_support"]

# Allowed values of the "event" column.
EVENT_TYPES = [
    "create",          # a new rule was added to the rule base
    "remove_cap",      # a rule was deleted because max_rules was exceeded
    "merge",           # the newest rule was merged into an older one
    "prune",           # R2: a stale rule was removed
    "reset_remove",    # R4: a rule was removed by the partial reset
    "recalibrate",     # R3: the rule-creation statistics were re-estimated
    "drift_response",  # on_drift(t) was called (logged by R0-R4)
]

VARIANTS = ["baseline", "R0", "R1", "R2", "R3", "R4"]
DRIFT_TYPES = ["abrupt", "gradual", "incremental", "recurring", "none", "unknown"]


@runtime_checkable
class StreamModel(Protocol):
    """A classifier that learns one sample at a time. Implemented by WS-A, consumed by WS-B.

    The runner calls the methods in test-then-train order (see the module docstring):
    ``predict_one(x_t)`` first, then ``learn_one(x_t, y_t)``, then possibly ``on_drift(t)``.
    """

    # Structural events appended by the model itself; each dict has the keys EVENT_COLUMNS.
    # The "baseline" variant never appends anything (the original class is not instrumented).
    events: list[dict]

    @property
    def n_rules_(self) -> int:
        """Current number of fuzzy rules in the rule base."""
        ...

    def predict_one(self, x: np.ndarray) -> int:
        """Return the predicted class (0..C-1) for one sample.

        TEST step: must not change the model and is called BEFORE learn_one for the same x.
        """
        ...

    def learn_one(self, x: np.ndarray, y: int) -> None:
        """Update the model with one labelled sample.

        TRAIN step: called only after the prediction for this x has been recorded.
        """
        ...

    def on_drift(self, t: int) -> None:
        """Structural response to a drift alarm at step t.

        Called by the runner right after ``learn_one`` at step t, when the trigger fired.
        """
        ...


def make_model(variant: str, n_features: int, n_classes: int, params: dict) -> StreamModel:
    """Build a model. The implementation lives in ``src/proposed/factory.py`` (import it from there).

    variant in {"baseline", "R0", "R1", "R2", "R3", "R4"}.
    "baseline" = BaselineAdapter around the untouched original class (events stay empty).
    """
    from src.proposed.factory import make_model as _make_model

    return _make_model(variant, n_features, n_classes, params)


class Trigger(Protocol):
    """Decides when ``model.on_drift`` is called. Implemented by WS-B.

    ``update`` is called once per step, AFTER ``learn_one``, with the 0/1 error of the
    prediction made at that step (1 = wrong). So a trigger only ever sees past errors.
    """

    name: str

    def update(self, error: int, t: int) -> bool:
        """Feed the error of step t; return True to fire at step t."""
        ...


@dataclass
class StreamData:
    """A whole stream held in memory, produced by WS-B.

    The runner walks through rows 0..n-1 in order, in test-then-train fashion; row t is
    predicted before its label y[t] is shown to the model.
    """

    name: str
    X: np.ndarray            # (n, n_features), already scaled
    y: np.ndarray            # (n,), integer labels 0..n_classes-1
    n_classes: int
    drift_points: list[int]  # sample indices where the concept changes (empty if none/unknown)
    drift_type: str          # "abrupt"|"gradual"|"incremental"|"recurring"|"none"|"unknown"
    seed: int
