# Decisions log

Method decisions (parameters, definitions, stream choices), one entry per decision, with date and
reason. Any protocol change after M6 (20 Nov 2026) must be recorded here.

| Date | Decision | Reason | Decided by |
|------|----------|--------|------------|
| 2026-11-12 | Baseline model = `EvolvingNeuroFuzzyUnimSafe(max_rules=5, tau_merge=0.62)`, other arguments at defaults; upstream commit in `src/baseline/UPSTREAM.md`. | Same values as upstream `exp_sota_comparison.py`; its other keyword arguments have no effect (CLAUDE.md §2). | Group |
| 2026-11-12 | "Rule activated" (used by `last_active_t`, `decayed_support`, R2, R4): a rule is activated at step t if it was created at t or was the winner at t (nearest rule, the one whose `support` gets +1 in `_update_one`). At most one rule per sample. `decayed_support` is the baseline `support` with forgetting λ. | The alternative "activation ≥ `act_min_update`" is expected to be almost always true (with weights 1/d and e=0.5 the UnimNeuron activation has a floor near 0.33–0.4), so R2 would almost never prune. The winner definition matches what the baseline's `support` already counts. | Person A (WS-A), to be confirmed by the group at M6 |
| 2026-12-01 | **Scaling.** Main setting = `warmup` (min–max fitted on the first `warmup_n=500` rows, no clipping). `global` (whole-stream min–max, as upstream) is kept only as a reproduction reference, run on a small set (Phase 4) into its own `--out` folder (run_ids do not include the scaling). `mve.yaml`/`mve_all.yaml` stay `global` because they reproduce the M8 report. | Professor (1 Dec): prefer the version without future information, keep the original as reference. Check on seeds 100–104 with R0: the model has no clipping and only uses distances and Gaussians, so values outside [0,1] are numerically safe. On the 6 synthetic streams 0.9–2.8% of post-warm-up rows have a value outside [0,1] (max excess 0.56); each such row creates a rule, but the overall creation rate changes by ≤0.05 and accuracy/kappa are identical to `global`. | Group, after professor's feedback |
| 2026-12-01 | **Elec2 without `date` in the main (warmup) runs only.** With `scaling: warmup`, `elec2` uses `drop_date: true` (7 features). The `global` reproduction reference keeps `date` (8 features, `drop_date: false`), exactly as upstream. The paper explains why (note in `paper/notes_for_final_paper.md`). | `date` is a time stamp rising from 0 to 1 over the file; with `warmup` it reaches 2262 and dominates every distance (kappa 0.133 → 0.001, the model predicts the majority class on 99.8% of samples). Without `date`: kappa 0.136 (`global`) vs 0.133 (`warmup`). | Group, after professor's feedback |
| 2026-12-01 | **Output folders carry the scaling:** `results/runs_warmup/` (main) and `results/runs_global/` (reproduction reference), each with its own index (`results/runs_warmup_index.csv`, ...). `results/runs/` keeps the M8 runs (global) untouched. | run_ids do not include the scaling, and the runner refuses to mix settings in one folder; the folder name makes the setting visible. | Group |
| 2026-12-01 | **Rule cap.** Main setting = `max_rules=5`, `tau_merge=0.62` (as upstream). A complementary analysis with more rules (e.g. 10, 20, 50) is run on a reduced design (Phase 3). | Professor (1 Dec): keep 5 as the baseline and study the impact of the restriction. | Group, after professor's feedback |
| 2026-12-01 | **Response and detector hyperparameters frozen at their defaults:** R1 G=500; R2 W=500, G=500; R3 B=200; R4 k=2, λ=0.99; ADWIN δ=0.002. They were **not tuned**: G, W, B, k, λ were set a priori in docs/TASKS.md (12 Nov) and δ is river's default. G and W (500) are shorter than every interval between drifts (`sea_recurring` n=10 000: 3333; gradual width 1000; M8 alarms came 567–727 samples after the drift). | No time to tune them on separate seeds before 10 Dec without risking the schedule; stating that they are untuned is more honest than a quick tuning. | Group, after professor's feedback |
| 2026-12-01 | **Main predictive metric = Cohen's κ** (accuracy reported next to it). Pre-drift level, drop and recovery are reported on windowed κ (WS-C to add next to the accuracy version). Whole-stream metrics are computed from t ≥ `warmup_n`, because rows before it are scaled with their own min/max. | In M8 accuracy 0.720 with κ≈0: accuracy only tracked the majority-class share. | Group, after professor's feedback |
| 2026-12-01 | **"Concept learned before the drift" criterion and main stream(s):** to be defined in Phase 2 (2–4 Dec), on seeds ≥ 100. Note: on seeds 100–104 the pre-drift κ (last 1000 samples) is 0.00 on every synthetic stream, including Agrawal. | Professor (1 Dec): recovery can only be assessed if the model learned the concept first. | pending |
| 2026-12-01 | **Seeds.** 1–10 = final results only; ≥ 100 = exploration and any tuning. Nothing is tuned on 1–10. | CLAUDE.md §3.10. | Group, after professor's feedback |
| 2026-12-01 | **Final deadline 10 Dec 2026** (was 11 Dec). | Moodle announcement, confirmed by the professor on 1 Dec. | Professor |

## Open

- "Concept learned" criterion and main stream(s) (Phase 2).
- Exact `max_rules` grid for the complementary analysis (Phase 3).
- Final experimental design replacing the 740-run `full.yaml` (Phase 4; the old file is kept).

## Closed

- Scaling (2026-12-01): `warmup` main, `global` reference.
- Response hyperparameters and ADWIN δ (2026-12-01): frozen at defaults, untuned.
