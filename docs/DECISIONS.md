# Decisions log

Method decisions (parameters, definitions, stream choices), one entry per decision, with date and
reason. Any protocol change after M6 (20 Nov 2026) must be recorded here.

| Date | Decision | Reason | Decided by |
|------|----------|--------|------------|
| 2026-11-12 | Baseline model = `EvolvingNeuroFuzzyUnimSafe(max_rules=5, tau_merge=0.62)`, other arguments at defaults; upstream commit in `src/baseline/UPSTREAM.md`. | Same values as upstream `exp_sota_comparison.py`; its other keyword arguments have no effect (CLAUDE.md §2). | Group |

## Open (to close at M6)

- Scaling: `global` vs `warmup` (CLAUDE.md §6).
- Response hyperparameters: G, W, B, k, lambda, ADWIN delta (CLAUDE.md §6).
- Definition of "rule activated" for R2 (docs/TASKS.md, WS-A).
