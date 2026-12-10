# dsm-t14 — Drift-Triggered Structural Adaptation

NOVA IMS, Data Stream Mining, group capstone (Topic 14). We extend the evolving neuro-fuzzy
classifier `EvolvingNeuroFuzzyUnimSafe` (repository `pdecampossouza/UnimNeuron-EvolvingNF`) with
structural responses to drift alarms.

**Final paper:** [`paper/final/final_paper.pdf`](paper/final/final_paper.pdf) —
*Protect, Prune, Recalibrate or Reset? Drift-Triggered Structural Responses in a Capped Evolving
Neuro-Fuzzy Classifier.*

**Research question.** When an ADWIN detector signals concept drift, which structural response of
the rule base gives the best post-drift recovery, at what cost in structural churn, false alarms
and runtime, and does the answer depend on the drift type?

| Variant | What happens at an alarm |
|---|---|
| `baseline` | Original class, untouched (no detector). |
| `R0` | Detector only: alarms are logged, the model is unchanged (same predictions as `baseline`). |
| `R1` | Protect new rules: rules created after the alarm cannot be deleted by the rule cap for a grace period. |
| `R2` | Prune stale rules: delete the rules not activated in the last W samples; for a while, the cap then deletes the stalest rule instead of the least supported one. |
| `R3` | Recalibrate the rule-creation criterion: re-estimate the global statistics (`global_mean`, `global_X2`, `K`) from the last B inputs only. |
| `R4` | Partial reset: keep only the k rules with the highest recent (decayed) support. |

Triggers: `adwin` (main), `oracle` (fires exactly at the known drift points), `random` (same
number of firings as ADWIN on that stream and seed, at random positions), `none` (baseline).

Protocol, design and metric definitions: `docs/DECISIONS.md` (frozen on 2026-12-01, before the
final runs). Interfaces between the code modules: `src/contracts.py`.

## Authors

Group 14, Data Stream Mining, NOVA IMS (2026):

- Ana Gil
- Beatriz Pereira
- João Guerra
- Pedro Correia
- Verónica Vitorino

## Repository layout

| Path | Content |
|---|---|
| `src/baseline/` | Verbatim copy of the upstream model (commit in `src/baseline/UPSTREAM.md`). Never edited: every change is a subclass in `src/proposed/`. |
| `src/proposed/` | Instrumented subclass, responses R0–R4, `make_model` factory. |
| `src/utils/` | Streams, triggers, prequential (test-then-train) runner. |
| `src/analysis/` | Metrics (kappa-based drop and recovery, churn, rule survival), statistics, tables, figures. |
| `src/contracts.py` | Interfaces shared by the modules (model, trigger, stream, event columns). |
| `experiments/run_experiments.py` | Runs a YAML config: one folder per run. |
| `experiments/analyze.py` | Turns a folder of runs into tables (CSV, LaTeX) and figures (PDF). |
| `experiments/configs/` | YAML configs. The final design is `full_v2*.yaml`; `smoke.yaml` is a quick integration check; earlier designs are in `archive/`. |
| `tests/` | pytest suite (synthetic result sets with hand-computed values in `tests/fixtures/`). |
| `results/warmup/` | **Final results**: tables (CSV, LaTeX) and figures (PDF) used in the paper. |
| `results/warmup_timing/` | Runtime and peak memory at `max_rules=5` from sequential runs: the source of the paper's cost figures (Section V-E). |
| `results/global/` | Reproduction reference (whole-stream scaling, baseline only). |
| `results/archive/` | Earlier experiments, kept for the record (see section 5). |
| `paper/` | Final paper (`final/`: PDF, LaTeX source and its three figures, copied from `results/warmup/figures/`; build with `pdflatex final_paper.tex`), Related Work and references (`related_work/`), supplementary material (`supplementary/`), M5 project proposal with the research question and hypotheses as stated before the experiments (`m5_proposal/`; later changes are logged in `docs/DECISIONS.md`), M8 progress report (`m8_report/`). |
| `docs/` | Decisions log (`DECISIONS.md`) and AI-use log (`AI_USE.md`). |

## 1. Installation (Windows / PowerShell, Python 3.11)

Clone the repository with git rather than downloading a ZIP: the runner records the git commit
of the code in every run and stops if there is no `.git` folder, and the tests that check this
fail without it.

```powershell
git clone https://github.com/pedrocorreia-lab/dsm-t14.git
cd dsm-t14
```

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Always call `.\.venv\Scripts\python.exe` explicitly (on macOS/Linux: `.venv/bin/python`).
`requirements-lock.txt` is the exact environment of the reference machine (Python 3.11.5,
river 0.26.1). Run every command from the repository root. If Anaconda is also installed, run
`conda deactivate` first so that the venv is built with the right interpreter (check with
`.\.venv\Scripts\python.exe --version`).
The whole test suite takes about 2–4 minutes.

## 2. Reproduce the final experiments

Seeds 1–10, warm-up scaling (min–max fitted on the first 500 samples), `max_rules=5` unless
stated. The model is deterministic: all variation between runs comes from the stream seed (and the
random trigger's seed). The full set is 1103 runs, about 45 minutes in total on the reference
machine. Add `--dry-run` to any command to list its runs without running them. An existing run
folder is skipped, never overwritten (unless `--force`).

```powershell
# Main design (736 runs): Gaussian streams (H2/H3), SEA/Agrawal (H1), sea_none, elec2
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2.yaml --out results/runs_warmup --jobs 6
# Extra streams (180 runs, same folder): rbf_incremental, gaussian_gradual, gaussian_recurring
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_extra.yaml --out results/runs_warmup --jobs 6
# Rule-cap analysis (50 + 50 + 20 runs), sequential so that runtimes are comparable
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_maxrules10.yaml --out results/runs_warmup_maxrules10 --jobs 1
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_maxrules20.yaml --out results/runs_warmup_maxrules20 --jobs 1
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_maxrules50.yaml --out results/runs_warmup_maxrules50 --jobs 1
# Runtime and memory at max_rules=5 (36 runs): the only source of us/sample and peak memory
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_timing.yaml --out results/runs_warmup_timing --jobs 1
# Reproduction reference (31 runs): whole-stream scaling as in the upstream script, baseline only
.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full_v2_global.yaml --out results/runs_global --jobs 6
```

Each run writes `results/<folder>/<stream>__s<seed>__<variant>__<trigger>/` with `config.json`
(all parameters, git commit, package versions), `per_sample.csv`, `events.csv` and
`summary.json`. Run folders are not committed (size); the analysis outputs are.

Runtimes (µs/sample) from the parallel runs (`--jobs 6`) are not comparable: the paper uses only
the `--jobs 1` folders (`runs_warmup_timing`, `runs_warmup_maxrules*`).

## 3. Reproduce the analysis

```powershell
# Main analysis (about 5 minutes): tables and figures in results/warmup/
.\.venv\Scripts\python.exe -m experiments.analyze --runs results/runs_warmup --out results/warmup --maxrules results/runs_warmup_maxrules10 results/runs_warmup_maxrules20 results/runs_warmup_maxrules50 --timing results/runs_warmup_timing
# Reproduction reference: per-run CSV files only (baseline only, nothing to compare)
.\.venv\Scripts\python.exe -m experiments.analyze --runs results/runs_global --out results/global
```

Existing outputs are not replaced unless `--force` is given. The main metric is Cohen's kappa;
drop and recovery are measured on kappa over a sliding window of 500 samples (definitions in
`docs/DECISIONS.md`, 2026-12-01). Accuracy-based versions are kept as secondary outputs.

Main outputs in `results/warmup/`:

| Question | Tables (`tables/`) | Figures (`figures/`) |
|---|---|---|
| H1: does the baseline change structure after a drift? | `rule_survival.tex`, `maxrules.tex` | `n_rules_<stream>.pdf`, `churn_<stream>.pdf` |
| H2/H3: recovery when the response fires exactly at the drift (oracle) | `recovery_oracle.tex`, `wilcoxon_oracle_vs_control.csv`, `friedman_oracle.csv` | `kappa_oracle_<stream>.pdf` |
| Learning before the drift and detection (ADWIN) | `learn_before.tex`, `kappa.tex`, `mean_k_drop.tex`, `mean_k_recovery_time.tex`, `mean_kappa_post.tex` | `kappa_<stream>.pdf`, `cd_kappa.pdf` |
| Statistics over the ADWIN runs | `friedman_within_streams.csv`, `friedman_across_streams.csv`, `wilcoxon_vs_control.csv`, `wilcoxon_k_recovery.tex` | |
| Runtime and memory (sequential runs) | `maxrules.tex` (caps 5–20); `results/warmup_timing/tables/us_per_sample.tex` and `metrics_per_run.csv` (cap 5, incl. `peak_mem_kb`) | |
| False alarms | `mean_false_alarm_delta.tex`, `alarm_metrics.csv` | |
| Every number per run / per drift | `metrics_per_run.csv`, `drift_metrics.csv`, `oracle_metrics_per_run.csv`, `maxrules_per_run.csv` | |

## 4. Supplementary material

`paper/supplementary/` documents issues found in the reference implementation (notes S1–S6) and
reproduces the evidence: `.\.venv\Scripts\python.exe -m paper.supplementary.check_upstream --out paper/supplementary/check_upstream_output.txt`
(about 1 minute; clones the upstream repository at the recorded commit). The exploration that led
to the final design (seeds >= 100 only, never the final seeds) is in
`paper/supplementary/diagnostics/`.

## 5. Archive (earlier experiments, kept for the record)

Not used for the paper's numbers, but kept because they document how the design evolved.

| Path | What it is |
|---|---|
| `experiments/configs/archive/` | Earlier designs (before 2026-12-01): `mve.yaml`, `mve_all.yaml` (M8 report), `full.yaml` (M6 design, never run). |
| `results/archive/mve_all/` | Analysis of the M8 progress-report runs (whole-stream scaling); figures rebuilt by `paper/m8_report/make_figures.py`. |
| `results/archive/warmup_maxrules{10,20,50}/` | Separate analyses of those run folders, superseded by `results/warmup/tables/maxrules.tex`. |
| `results/archive/prelim_kappa/` | Preliminary kappa summary of the final runs, an independent check of the analysis code (`paper/supplementary/diagnostics/prelim_kappa_summary.py`). |

## 6. Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite checks, among other things, that the vendored baseline gives exactly the same
predictions as the upstream class, that the prequential loop is strictly test-then-train, and the
metrics against result sets with hand-computed values (`tests/fixtures/`).

## License

The vendored baseline in `src/baseline/` is third-party code under the MIT License; see
`THIRD_PARTY_NOTICES.md`.

## AI use

The group used Claude Code (Anthropic) as a coding assistant; every session is logged in
`docs/AI_USE.md`.
