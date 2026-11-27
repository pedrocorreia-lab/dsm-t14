# AI use log

After each Claude Code session, append 1–3 lines: date, workstream, what Claude Code did.
This feeds the mandatory AI-use statement.

- 2026-11-12 · Step 0 (Pedro) · Claude Code created the repository structure, copied the three
  upstream baseline files unchanged, wrote `src/contracts.py`, `BaselineAdapter`, `make_model()`
  (baseline only), the requirements files and the baseline equivalence test.
- 2026-11-12 to 2026-11-16 · WS-A (Person A) · Claude Code explained the baseline's rule creation,
  cap and merge logic, proposed the plan, and wrote `InstrumentedSafe`, the responses R0–R4,
  the full `make_model()` and the tests `tests/test_proposed_*.py`. Person A chose the definition of
  "rule activated", approved the plan and asked for the empty-buffer rule in R3.
- 2026-11-16 · WS-A (Person A) · Claude Code ran a short check (SEA 0→2, n=4000, forced alarm) and
  reported that the baseline creates a rule on ~90% of samples and predicts the majority class.
  It then diagnosed the cause with read-only scripts (no repository code changed): almost every
  sample updates the class histogram of every rule, so all rules converge to the class prior.
- 2026-11-25 · WS-A (Person A) · Claude Code reviewed the three pushed branches against the contract,
  made `on_drift(t)` fail loudly when t differs from the model's own sample index (+ test), and ran
  a throw-away integration of A+B+C (pytest, smoke config, analyze) without committing it.
- 2026-11-27 · WS-A (Pedro) · Claude Code wrote the review of PR #3 (WS-B) with a check of label change and
  class balance per stream, and, after the reviews of PR #1, stopped merges from counting as rule
  activations (+ test) and documented the meaning of the event columns in `_log`.
