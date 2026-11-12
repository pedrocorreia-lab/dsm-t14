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
