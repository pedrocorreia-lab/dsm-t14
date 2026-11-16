# Decisions log

Method decisions (parameters, definitions, stream choices), one entry per decision, with date and
reason. Any protocol change after M6 (20 Nov 2026) must be recorded here.

| Date | Decision | Reason | Decided by |
|------|----------|--------|------------|
| 2026-11-12 | Baseline model = `EvolvingNeuroFuzzyUnimSafe(max_rules=5, tau_merge=0.62)`, other arguments at defaults; upstream commit in `src/baseline/UPSTREAM.md`. | Same values as upstream `exp_sota_comparison.py`; its other keyword arguments have no effect (CLAUDE.md §2). | Group |
| 2026-11-12 | "Rule activated" (used by `last_active_t`, `decayed_support`, R2, R4): a rule is activated at step t if it was created at t or was the winner at t (nearest rule, the one whose `support` gets +1 in `_update_one`). At most one rule per sample. `decayed_support` is the baseline `support` with forgetting λ. | The alternative "activation ≥ `act_min_update`" is expected to be almost always true (with weights 1/d and e=0.5 the UnimNeuron activation has a floor near 0.33–0.4), so R2 would almost never prune. The winner definition matches what the baseline's `support` already counts. | Person A (WS-A), to be confirmed by the group at M6 |

## Open (to close at M6)

- Scaling: `global` vs `warmup` (CLAUDE.md §6).
- Response hyperparameters: G, W, B, k, lambda, ADWIN delta (CLAUDE.md §6).