# AI use log

After each Claude Code session, append 1–3 lines: date, workstream, what Claude Code did.
This feeds the mandatory AI-use statement.

- 2026-11-12 · Step 0 (Pedro) · Claude Code created the repository structure, copied the three
  upstream baseline files unchanged, wrote `src/contracts.py`, `BaselineAdapter`, `make_model()`
  (baseline only), the requirements files and the baseline equivalence test.
- 2026-11-12 · WS-C (Person C) · Claude Code wrote the fake-run generator with hand-computed
  expected values, `src/analysis/{metrics,stats,plots,tables}.py`, `experiments/analyze.py` and
  their tests; metric definitions and edge cases were proposed by Claude Code and approved by C.
- 2026-11-27 · WS-C (applied by Pedro, at his request) · Claude Code flagged random runs that never fired
  (`random_never_fired`, left out of the comparisons) and added the H1 table `rule_survival.tex` (+ tests).
- 2026-11-27 · WS-C (Ana) · Claude Code reinstalled the environment from the lock file (70 tests
  pass), reviewed PR #1 (WS-A) locally with git, as `gh` is not installed, and ran its tests in a
  scratch export. It wrote `review_PR1_WS-A.md` (not committed, not published) and proposed the M8
  analysis plan; no analysis code was changed.
- 2026-12-01 · WS-C (Ana) · Claude Code implemented the three analysis changes of the frozen protocol
  (kappa-based drop/recovery with "not learned", learning-before vs oracle recovery tables and tests,
  max_rules table), a second fake result set with hand-computed kappa values, and a 50x faster
  `rule_survival`; checked end to end on small real runs of the m6-protocol runner (scratch copy).
- 2026-12-01 · WS-C (Ana) · Claude Code re-checked PR #1 (WS-A) at `d6905b7` (merge no longer counted as an
  activation): baseline untouched, 70 tests pass in a scratch export; updated `review_PR1_WS-A.md` (not committed).
- 2026-12-08 · WS-C (Ana) · Claude Code proposed the final set of 3 tables + 3 figures from results/warmup,
  wrote `paper/final/results_draft.md` (H1–H3 and R3 with the oracle Wilcoxon–Holm/Friedman results; one extra
  test on pre-drift kappa is labelled as not pre-registered) and adjusted `plots.py` (no alarm ticks when
  triggers are mixed, band clipped to the metric's range) with tests. No definition or parameter was changed.
