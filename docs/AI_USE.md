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
