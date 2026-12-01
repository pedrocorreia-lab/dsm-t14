# CLAUDE.md — DSM Final Project, Topic 14 (Drift-Triggered Structural Adaptation)

This file is read by Claude Code at the start of every session. Keep it short and true.
If something here becomes wrong, fix this file in the same commit.

## 1. What this project is

NOVA IMS, Data Stream Mining, group capstone. We extend the evolving neuro-fuzzy classifier
`EvolvingNeuroFuzzyUnimSafe` (repo `pdecampossouza/UnimNeuron-EvolvingNF`, file `ENF_UnimNeuron_Safe.py`).

**Research question.** When an ADWIN detector signals concept drift, which structural response of the
rule base — R1 protect new rules, R2 prune stale rules, R3 recalibrate the rule-creation criterion,
R4 partial reset — gives the best post-drift recovery, at what cost in structural churn, false alarms
and runtime, and does the answer depend on the drift type?

**Hypotheses.** H1: in the unchanged baseline, ADWIN alarms are followed by almost no structural change,
because new rules are removed by the rule cap. H2: R1/R3 recover faster after abrupt drift with little
extra churn. H3: R2/R4 help after abrupt drift but hurt after recurring drift and false alarms.

**Arms.** `baseline` (original class, untouched) · `R0` detector only (alarms logged, model unchanged) ·
`R1`–`R4` (detector + response). Triggers: `adwin` (main), `oracle` (fires at known drift points),
`random` (same number of firings as ADWIN on that stream/seed, random positions), `none`.

**Deadlines.** M6 protocol freeze 20 Nov · M7 implementation checkpoint 26 Nov · M8 progress report
27 Nov · M10 final paper + reproducible code **10 Dec 2026** (moved from 11 Dec).

## 2. Facts about the baseline you must not forget

- `_update_one()` creates a rule when x falls outside the range of rule centres measured from
  `global_mean`, or when the nearest rule is farther than `SIGMAg`. `global_mean`, `global_X2`, `K` are
  cumulative since sample 1 (target of R3).
- `_create_rule()` enforces `max_rules` by deleting the rule with the lowest `support`. New rules have
  support 1, so the new rule is usually the one deleted (target of R1). `support` never decays and
  there is no rule age or last-activation record (targets of R2/R4).
- `_maybe_merge_last_rule()` merges the newest rule into the most similar old one.
- Consequents: class histograms with exponential forgetting `forget_counts=0.99`.
- `self.rng` is created but never used: **the model is deterministic**. All run-to-run variation comes
  from the stream seed (and the random trigger's seed).
- `exp_sota_comparison.py` builds the Safe model with `max_rules=5, tau_merge=0.62`; the other keyword
  arguments it passes (`safe_threshold`, `min_firing_for_update`, `drift_sensitivity`) are swallowed by
  `**kwargs` and have no effect. Use `max_rules=5, tau_merge=0.62`, everything else at defaults.
- The original script scales with min–max over the **whole** stream (uses future data). We use `warmup`
  scaling as the main setting and keep `global` only as a reproduction reference (docs/DECISIONS.md).
- The upstream "drift" streams have **no real concept drift**: `ConceptDrift_Agrawal` switches from
  `Agrawal(seed=1)` to `Agrawal(seed=2)`, both with `classification_function=0` (same concept, only the
  sampling seed changes), and `RandomRBFDrift()` uses the default `change_speed=0.0`. Our streams must
  set the concept change explicitly (different `classification_function` / SEA `variant`,
  `change_speed > 0`). Checked with river 0.26.1.
- `exp_sota_comparison.py` does not run as-is (`ModuleNotFoundError: enfs_uni0_evolving`). We do not
  depend on it; we only borrow its dataset definitions and hyperparameters.

## 3. Hard rules

1. **Never edit anything in `src/baseline/`.** It is a verbatim copy of the upstream files
   (commit recorded in `src/baseline/UPSTREAM.md`). Extend by subclassing in `src/proposed/`.
2. **Test-then-train order is sacred.** At step t: predict x_t → record error → learn (x_t, y_t) →
   update trigger with the error → if it fires, call `model.on_drift(t)`. Nothing may use y_t or any
   future sample before the prediction for x_t is recorded.
3. **Do not change `src/contracts.py` on your own.** It is the agreement between the three workstreams.
   If a change is needed, stop and tell the user; it needs group agreement and one dedicated commit.
4. **Stay inside your workstream's folders** (see §5) unless the user explicitly asks otherwise.
5. No hard-coded absolute paths. Paths are relative to the repo root (use `pathlib`).
6. Never overwrite or delete results. Each run writes to its own `results/runs/<run_id>/`; if it exists,
   skip it (or fail) unless `--force` is passed.
7. Every random choice takes an explicit seed from the config.
8. Fail loudly when a dataset, config key or dependency is missing. No silent fallbacks.
9. Every change to model or metric code comes with a pytest test. Run the tests before saying "done".
10. Do not tune hyperparameters on the streams used for the final results after seeing those results.
    Any protocol change after M6 (20 Nov) goes in `docs/DECISIONS.md` with date and reason.

## 4. Contracts (authoritative copy lives in `src/contracts.py`)

```python
class StreamModel(Protocol):          # implemented by WS-A, consumed by WS-B
    events: list[dict]                # appended by the model, see EVENT_COLUMNS
    @property
    def n_rules_(self) -> int: ...
    def predict_one(self, x: np.ndarray) -> int: ...
    def learn_one(self, x: np.ndarray, y: int) -> None: ...
    def on_drift(self, t: int) -> None: ...   # called by the runner right after learn_one at step t

def make_model(variant: str, n_features: int, n_classes: int, params: dict) -> StreamModel
    # variant in {"baseline", "R0", "R1", "R2", "R3", "R4"}; lives in src/proposed/factory.py
    # "baseline" = BaselineAdapter around the untouched original class (events stay empty)

class Trigger(Protocol):              # WS-B
    name: str
    def update(self, error: int, t: int) -> bool: ...   # True = fire at step t

@dataclass
class StreamData:                     # WS-B
    name: str; X: np.ndarray; y: np.ndarray; n_classes: int
    drift_points: list[int]; drift_type: str   # "abrupt"|"gradual"|"incremental"|"recurring"|"none"|"unknown"
    seed: int

EVENT_COLUMNS = ["t", "event", "rule_id", "rule_age", "rule_support"]
# event in {"create", "remove_cap", "merge", "prune", "reset_remove", "recalibrate", "drift_response"}
```

**Results layout (written by WS-B, read by WS-C).** `run_id = f"{stream}__s{seed}__{variant}__{trigger}"`

```
results/runs/<run_id>/
  config.json        stream, seed, n, variant, trigger, all params, git commit, package versions, timestamp
  per_sample.csv     t, y, y_hat, correct, n_rules, alarm            (one row per sample, int columns)
  events.csv         EVENT_COLUMNS                                   (may be empty, header always present)
  summary.json       n, final_acc, n_alarms, alarm_ts, drift_points, drift_type,
                     runtime_s, us_per_sample, peak_mem_kb
results/runs_index.csv   one row per finished run: run_id, stream, seed, variant, trigger, path
```

## 5. Workstreams and ownership

| WS | Owner | Owns (write access) |
|----|-------|---------------------|
| A — model + responses | Person A | `src/proposed/`, `tests/test_proposed_*.py` |
| B — streams, triggers, runner, configs | Person B | `src/utils/`, `experiments/run_experiments.py`, `experiments/configs/`, `tests/test_utils_*.py` |
| C — metrics, statistics, figures, tables | Person C | `src/analysis/`, `experiments/analyze.py`, `tests/test_analysis_*.py`, `tests/fixtures/` |

Shared (change only with the group): `src/contracts.py`, `CLAUDE.md`, `requirements.txt`, `docs/`.
Details per workstream: `docs/TASKS.md`.

## 6. Protocol decisions (authoritative list in `docs/DECISIONS.md`)

- Closed 2026-12-01, after the professor's feedback: scaling `warmup` (main) / `global` (reference
  only, own `--out` folder); `max_rules=5` main + complementary analysis with more rules; response
  hyperparameters and ADWIN delta frozen at defaults (untuned); main metric Cohen's kappa;
  `elec2` without the `date` feature.
- Closed 2026-12-01 (Phase 2): "concept learned" criterion; H1 on `sea_abrupt`/`agrawal_abrupt`,
  H2/H3 on `gaussian_*` (label swap) and `gaussian_shift_*` (groups move: needs new rules).
- Closed 2026-12-01 (Phase 4): final design `full_v2*.yaml` and the recovery-metric definitions
  (kappa-based, frozen before the final runs). Nothing is open; any change goes to docs/DECISIONS.md.

## 7. Environment and commands (Windows / PowerShell; on macOS use `.venv/bin/python`)

- Python **3.11** for everyone (reference machine: 3.11.5). venv at `.venv` in the repo root.
  **Always** call `.\.venv\Scripts\python.exe` explicitly: the reference machine also has Anaconda,
  and plain `python` may resolve to it.
- The team uses Claude Code through the **Code tab of the Claude desktop app** (Local environment,
  repo root as project folder). Run shell commands from the repo root.
- Exact environment: `requirements-lock.txt` (output of `pip freeze` on the reference machine).
  Install: `.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`.
  `requirements.txt` holds the direct dependencies. When a dependency is added, update both files in
  the same commit and tell the user, because everyone must reinstall.
- Tests: `.\.venv\Scripts\python.exe -m pytest -q`
- Run experiments: `.\.venv\Scripts\python.exe -m experiments.run_experiments --config experiments/configs/full.yaml --out results/runs_warmup`
- Analyse: `.\.venv\Scripts\python.exe -m experiments.analyze --runs results/runs_warmup --out results/warmup`
- **`--out` folders always name the scaling:** `results/runs_warmup/` (main) and `results/runs_global/`
  (reproduction reference), analysis in `results/warmup/` and `results/global/`. `results/runs/` holds
  only the M8 runs (`mve`/`mve_all`, global). Exploration (seeds >= 100) goes to
  `results/explore_<scaling>/...` or the scratchpad, never into the final folders.
- Run everything from the repo root (imports rely on it; `pytest.ini` sets `pythonpath = .`).
- Long runs: print progress, and for anything expected to take more than ~10 minutes tell the user
  first and suggest a reduced run.
- Final experiments are run on the reference machine only, so runtimes are comparable.

## 8. How to work in this repo

- Before editing, read the relevant files and state a short plan. For anything touching `contracts.py`,
  the prequential loop, or rule removal logic, wait for the user's OK on the plan.
- Work on the branch that is checked out in the folder; do not create git worktrees or new branches
  unless asked. Prefer small commits on the workstream branch (`ws-a-model`, `ws-b-runner`,
  `ws-c-analysis`) with messages like `WS-A: add R1 grace period + tests`. Never push to `main`
  directly; never force-push.
- Explain non-obvious code in comments in plain English: every team member will be questioned on it
  in the oral defence.
- When you used a non-trivial idea from a paper, say which one so it can be checked; never invent a
  reference.
- After each work session, append 1–3 lines to `docs/AI_USE.md` (date, workstream, what Claude Code
  did). This feeds the mandatory AI-use statement.
- Code, comments, commit messages and docs inside `src/` are in English.
