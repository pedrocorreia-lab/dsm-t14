# AI use log

After each Claude Code session, append 1–3 lines: date, workstream, what Claude Code did.
This feeds the mandatory AI-use statement.

- 2026-11-12 · Step 0 (Pedro) · Claude Code created the repository structure, copied the three
  upstream baseline files unchanged, wrote `src/contracts.py`, `BaselineAdapter`, `make_model()`
  (baseline only), the requirements files and the baseline equivalence test.
- 2026-11-12 · WS-B (Beatriz) · Claude Code checked the river 0.26.1 signatures, found that
  `ConceptDriftStream(width=1)` overflows and that SEA 0→2 changes only ~7.5% of labels, then wrote
  `src/utils/{streams,triggers,prequential}.py`, `experiments/run_experiments.py`, the
  smoke/mve/full configs and their tests, and ran `smoke.yaml` with the baseline variant.
- 2026-11-25 · WS-B (Beatriz) · Claude Code renamed the R3/R4 config keys to WS-A's names (with a test),
  made the runner refuse to skip a run_id that exists with other settings (smoke vs mve), and ran
  smoke + mve against WS-A's code in a scratch copy (not results) to diagnose the majority-class issue.
