# Diagnostics (exploration seeds >= 100 only)

Run from the repo root with `.\.venv\Scripts\python.exe <script>`. Read-only with respect to `src/baseline/`.

| Script | Output | What it shows |
|---|---|---|
| `scaling_check.py` | `scaling_check.csv` | Phase 1 (2026-12-01): warmup vs global scaling with R0, seeds 100-104: values outside [0,1], rule-creation rate, accuracy, kappa. |
| `diag_phase2_step0.py` | `diag_phase2_step0_output.txt` | Phase 2 step 0 (2026-12-01): which branch of `_update_one` creates each rule; sanity check on two well-separated Gaussians; reproduction of the upstream `exp_sota_comparison.py` numbers for the Safe model, with kappa and majority-class share added. |
