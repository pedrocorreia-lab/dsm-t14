"""InstrumentedSafe: the original model plus per-rule bookkeeping, an event log and a
drift-response hook. The baseline file is not edited; everything is done by subclassing.

What is added
-------------
* Per rule: ``rule_id`` (unique, never reused), ``born_t``, ``last_active_t`` and
  ``decayed_support``.
* ``self.events``: one dict (keys = contracts.EVENT_COLUMNS) per structural event.
* ``on_drift(t)``: logs the alarm and hands over to a ``Response`` object (responses.py).

What is NOT changed
-------------------
The learning and prediction arithmetic. With the default response (R0) this class makes
exactly the same predictions and has exactly the same rule base as the baseline at every
step (tests/test_proposed_instrumented.py). So any difference seen in R1-R4 comes from the
response, not from the instrumentation.

Definition of "rule activated" (group decision, docs/DECISIONS.md)
------------------------------------------------------------------
A rule is activated at step t if it was created at t, or if it was the WINNER at t: the
nearest rule, whose centre was moved and whose ``support`` got +1 in ``_update_one``.
At most one rule is activated per sample. Hence:

    last_active_t   = last step at which the rule was created or won
    decayed_support = lambda * decayed_support + (1 if activated else 0)

``decayed_support`` is therefore the baseline's ``support`` counter with exponential
forgetting (lambda = ``support_decay``); with lambda = 1 the two are identical.

Merges are NOT activations. When the baseline merges the newest rule into an older one,
the older rule's ``support`` also goes up (it absorbs the new rule's support). That rise
must not be mistaken for a win, so the merge target keeps its ``last_active_t``; its
``decayed_support`` absorbs the new rule's ``decayed_support``, mirroring what the
baseline does with ``support``. (Merges only happen on steps where a rule was created, and
on those steps there is no winner, so nothing else is lost.) With our configuration
(max_rules=5) the baseline never merges, so this case matters only for other settings.

Time
----
``self._t`` is the 0-based index of the sample being learned (first learn_one -> 0), the
same t the runner uses. The baseline's own counter ``K`` cannot serve as a clock because
R3 overwrites it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from src.baseline.ENF_UnimNeuron_Safe import ENFRuleSafe, EvolvingNeuroFuzzyUnimSafe
from src.contracts import EVENT_TYPES
from src.proposed.responses import NoResponse, Response

# Value written in rule_id / rule_age / rule_support for events that do not concern one
# specific rule ("drift_response", "recalibrate"). Keeps those columns integer in events.csv.
NO_RULE = -1


@dataclass
class InstrumentedRule(ENFRuleSafe):
    """A baseline rule with four extra bookkeeping fields (they never enter the maths)."""

    rule_id: int = NO_RULE
    born_t: int = 0
    last_active_t: int = 0
    decayed_support: float = 1.0


class InstrumentedSafe(EvolvingNeuroFuzzyUnimSafe):
    """Original model + rule bookkeeping + event log + drift response. See module docstring."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        response: Optional[Response] = None,
        support_decay: float = 0.99,
        **model_kwargs,
    ):
        super().__init__(n_features=n_features, n_classes=n_classes, **model_kwargs)
        if not 0.0 < float(support_decay) <= 1.0:
            raise ValueError(f"support_decay must be in (0, 1], got {support_decay!r}")
        self.support_decay = float(support_decay)
        self.response: Response = response if response is not None else NoResponse()
        self.events: list[dict] = []
        self._t: int = -1          # index of the sample being learned; -1 = nothing learned yet
        self._next_rule_id: int = 0
        self._merge_targets: set[int] = set()  # reset at every learn_one

    # ------------------------------------------------------------------
    # StreamModel interface (src/contracts.py)
    # ------------------------------------------------------------------

    def predict_one(self, x: np.ndarray) -> int:
        # TEST step: the baseline's _predict_one only reads the rule base.
        return int(self._predict_one(np.asarray(x, dtype=float).ravel()))

    def learn_one(self, x: np.ndarray, y: int) -> None:
        # TRAIN step: the runner calls this only after the prediction for x was recorded.
        x = np.asarray(x, dtype=float).ravel()
        self._t += 1

        # Remember every rule's support before the update. Afterwards, the rule whose
        # support went up is the winner of this step (see "rule activated" above).
        support_before = {r.rule_id: r.support for r in self.rules}
        # Filled by _maybe_merge_last_rule: rules whose support went up only because they
        # absorbed the newest rule in a merge (not a win, see "Merges are NOT activations").
        self._merge_targets: set[int] = set()

        self._update_one(x, int(y))  # the untouched baseline learning step

        for r in self.rules:
            old_support = support_before.get(r.rule_id)
            if old_support is None:
                # Born during this step: _create_rule already set decayed_support = 1 and
                # last_active_t = t, so there is nothing to decay yet.
                continue
            r.decayed_support *= self.support_decay
            if r.support > old_support and r.rule_id not in self._merge_targets:
                r.decayed_support += 1.0
                r.last_active_t = self._t

        self.response.after_learn(self, x, self._t)

    def on_drift(self, t: int) -> None:
        """Called by the runner right after learn_one at step t, when the trigger fired."""
        t = int(t)
        # The responses compare the alarm step t with born_t / last_active_t, which come from
        # this model's own clock self._t. If the runner's t were on another clock (1-based,
        # or not counting warm-up samples it did not feed to the model), R1 would protect
        # the wrong rules and R2 would prune the wrong ones, with no visible error.
        # So fail loudly (CLAUDE.md rule 8) instead of silently mixing two clocks.
        if t != self._t:
            raise ValueError(
                f"on_drift(t={t}) but the last sample learned has index {self._t} "
                "(-1 = none yet). The runner must call on_drift with the 0-based index of the "
                "sample it has just passed to learn_one, right after that call."
            )
        self._log(t, "drift_response")
        self.response.on_drift(self, t)

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        # Same batch API as the baseline, routed through learn_one so the clock and the
        # per-rule bookkeeping stay correct whichever entry point is used.
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        for xi, yi in zip(X, y):
            self.learn_one(xi, int(yi))

    # ------------------------------------------------------------------
    # Structural operations of the baseline, with logging added
    # ------------------------------------------------------------------

    def _create_rule(self, x: np.ndarray, y: int, sigma: float) -> None:
        """Rewrite of the baseline's _create_rule (8 lines), needed for two reasons:
        the rule must be an InstrumentedRule, and the choice of which rule the cap deletes
        must be open to the response (R1, R2). The arithmetic is copied unchanged.
        """
        w = self.current_feature_weights.copy()
        class_counts = np.zeros(self.n_classes, dtype=float)
        class_counts[y] = 1.0
        rule = InstrumentedRule(
            center=x.copy(),
            sigma=float(max(sigma, 1e-3)),
            support=1,
            w=w,
            class_counts=class_counts,
            rule_id=self._next_rule_id,
            born_t=self._t,
            last_active_t=self._t,   # being created counts as an activation
            decayed_support=1.0,
        )
        self._next_rule_id += 1
        self.rules.append(rule)
        self._log(self._t, "create", rule)

        # Enforce max_rules. The baseline always deletes argmin(support); here the response
        # decides, and its default is that same rule. The new rule is already in the list,
        # so (as in the baseline) it can be the one deleted.
        if self.max_rules is not None and self.n_rules_ > self.max_rules:
            idx = int(self.response.select_cap_victim(self, self._t))
            if not 0 <= idx < self.n_rules_:
                raise IndexError(f"select_cap_victim returned {idx} with {self.n_rules_} rules")
            self.remove_rules([idx], "remove_cap", self._t)

    def _maybe_merge_last_rule(self) -> None:
        """Baseline merge, unchanged; we only detect that it happened and log it.

        Note: with max_rules=5 the baseline never merges (it returns while
        n_rules <= min_rules_for_merge = 5, and a new rule has support 1 < 10), so "merge"
        events are not expected in our experiments.
        """
        n_before = self.n_rules_
        last = self.rules[-1] if self.rules else None
        support_before = {r.rule_id: r.support for r in self.rules[:-1]}
        super()._maybe_merge_last_rule()
        if self.n_rules_ < n_before:
            # The baseline pops the last rule after folding it into an older one.
            self._log(self._t, "merge", last)
            # Find the older rule that absorbed it: the only one whose support went up.
            for r in self.rules:
                if r.support > support_before[r.rule_id]:
                    self._merge_targets.add(r.rule_id)
                    r.decayed_support += last.decayed_support

    def remove_rules(self, indices: Iterable[int], event: str, t: int) -> None:
        """Delete the rules at these positions of self.rules, logging one event per rule.

        The single place where instrumented code removes rules (cap, R2 prune, R4 reset).
        """
        indices = sorted(set(int(i) for i in indices))
        for i in indices:
            self._log(t, event, self.rules[i])
        for i in reversed(indices):  # delete from the end so earlier positions stay valid
            del self.rules[i]

    # ------------------------------------------------------------------

    def _log(self, t: int, event: str, rule: Optional[InstrumentedRule] = None) -> None:
        """Append one event; keys are exactly contracts.EVENT_COLUMNS, all values but
        ``event`` are ints. rule_support is the baseline's integer ``support`` at that moment.

        What rule_id / rule_age / rule_support describe, per event (rule_age = t - born_t):
          create                     the new rule (age 0, support 1)
          remove_cap, prune,         the rule being deleted, just before deletion
          reset_remove
          merge                      the ABSORBED rule (the newest one, which disappears),
                                     with its support before the merge; the rule that
                                     absorbs it is not logged
          drift_response,            no single rule: all three are NO_RULE (-1)
          recalibrate
        """
        if event not in EVENT_TYPES:
            raise ValueError(f"Unknown event {event!r}; expected one of {EVENT_TYPES}")
        if rule is None:
            rule_id, rule_age, rule_support = NO_RULE, NO_RULE, NO_RULE
        else:
            rule_id, rule_age, rule_support = rule.rule_id, t - rule.born_t, int(rule.support)
        self.events.append(
            {
                "t": int(t),
                "event": event,
                "rule_id": int(rule_id),
                "rule_age": int(rule_age),
                "rule_support": int(rule_support),
            }
        )
