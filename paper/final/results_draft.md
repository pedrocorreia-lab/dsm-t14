# Results — draft (WS-C, 8 Dec)

Source: `results/warmup/tables/` (final runs, seeds 1–10, warm-up scaling, `max_rules = 5` unless
stated). Statistics as frozen in `docs/DECISIONS.md`: Friedman per stream over R0–R4, Wilcoxon
signed-rank against R0 with Holm correction over the four responses, Cliff's δ. With 10 seeds and
four comparisons, the smallest Holm-adjusted p-value that the test can reach is 0.0078 (all 10 seeds
favour one side). κ = Cohen's kappa; "κ after" = κ over the 2000 samples after the drift.

Proposed final set (3 tables, 3 figures):

- **Table I** `recovery_oracle.tex` (H2/H3, main): oracle trigger, so every response fires exactly at
  the drift and all variants are identical before it.
- **Table II** `maxrules.tex` (H1 and the rule cap).
- **Table III** `learn_before.tex`, restricted to the Gaussian streams (the deployable ADWIN result
  and the effect of reacting to false alarms). SEA/Agrawal rows are all κ = 0 and can be one
  sentence.
- **Fig. 1** `kappa_oracle_gaussian_shift_abrupt.pdf`, **Fig. 2** `kappa_oracle_gaussian_abrupt.pdf`
  (drift type), **Fig. 3** `kappa_gaussian_shift_recurring.pdf` (ADWIN, recurring drift).
- `rule_survival.tex` goes to the supplementary material; its R0 column is quoted in the text.

## H1 — the unchanged model does not change its structure after an alarm

In the R0 runs (identical predictions to the baseline) every rule created within 500 samples after an
ADWIN alarm was deleted by the rule cap in the step it was created, on every stream (share removed in
the same step 1.00 ± 0.00; 0 % of those rules lived 100 samples). The rule base is therefore
renewed constantly but never kept: on `gaussian_shift_abrupt` the model creates a rule on 993 of the
1000 samples after the drift and deletes all of them, so κ falls from 0.909 ± 0.067 before the drift to
0.011 ± 0.029 after it and never recovers (all 10 seeds censored at the end of the stream, Table I).
Raising the cap alone helps only partly: κ after the drift is 0.164 ± 0.146 with `max_rules = 10` and
0.372 ± 0.166 with 20, while the runtime grows from 297 to 559 and 967 µs per sample (sequential runs,
Table II). On `sea_abrupt` and `agrawal_abrupt` the model does not learn the concept before the drift
for any cap from 5 to 50 (κ = 0.000 before and after), so there is nothing to recover there and no
response changes it.

## H2 — R1 and R4 recover fastest after abrupt drift, without extra cost

With the oracle trigger on `gaussian_shift_abrupt`, R1 and R4 recover immediately (median recovery 0
samples; κ after 0.980 ± 0.036 and 0.985 ± 0.009, against 0.011 ± 0.029 for R0; Holm p = 0.0078,
Cliff's δ = 1.0 for both), and R2 follows (κ after 0.946 ± 0.049, p = 0.0078, δ = 1.0; one seed
censored). The Friedman test separates the five variants on every `gaussian_shift` stream and metric
(p ≤ 2.4 × 10⁻⁶); average ranks for κ after the drift on the abrupt stream are R1 1.5, R4 1.7, R2 2.8,
R3 4.45, R0 4.55. The same order holds for gradual drift (κ after: R1 0.951, R4 0.931, R2 0.877,
R0 0.052; Holm p = 0.0078 each). The responses do not add structural churn: in the 1000 samples after the
drift R1 creates fewer rules than R0 (562 ± 105 vs 993 ± 6, ADWIN runs, Table II) and runs at the
same cost (290 vs 297 µs per sample). R3 does not belong with the fast responses (see below), so H2 holds for R1 but not for
R3; R4 matches R1 under the oracle trigger.

## H3 — the answer depends on the drift type; reacting to false alarms rarely hurts

When only P(y|x) changes and the existing rules still cover the data (`gaussian_abrupt`, classes
swap), R0 recovers on its own through the forgetting of the consequents (1381 ± 592 samples, no
censored seed), so the structural responses matter less: R1 still improves κ after the drift
(0.824 vs 0.446, Holm p = 0.0078, δ = 0.76) and R2 to a lesser extent (0.691, p = 0.041), while R4
does not differ from R0 (0.515, p = 1.0; Friedman p = 3.6 × 10⁻⁴). After recurring drift the
prediction that R2/R4 would hurt is not supported: on `gaussian_shift_recurring` both recover
(κ after 0.954 and 0.930 vs 0.449 for R0, Holm p = 0.0078). False alarms could not be studied on
`sea_none`: the model predicts a single class there, so its error is constant and ADWIN raised no
alarm in any run. They come instead from the ADWIN alarms before the drift on the Gaussian streams
(5.5–11.1 false alarms per R0 run) and from the random trigger. Responding to those alarms mostly
helped: κ over the 1000 samples before the drift rose from 0.543 (R0) to 0.928 (R1) on
`gaussian_abrupt` and from 0.443 to 0.983 on `gaussian_shift_recurring` (additional Wilcoxon–Holm test
on the ADWIN runs, not part of the pre-registered set: p = 0.0078 for both). This is why the oracle
runs, where all variants start the drift from the same model, are the fair comparison of recovery.
The exception is R4: its partial reset made the model worse before the drift in 2 of 10 seeds on
`gaussian_shift_abrupt` (κ as low as 0.13) and in 4 of 10 on `gaussian_shift_gradual` (mean 0.656 vs
0.737 for R0; not significant, Holm p = 1.0), and with ADWIN its κ after the drift on
`gaussian_shift_abrupt` is 0.682 instead of 0.985 with the oracle. With the random trigger (as many
firings as ADWIN, at random positions) every response still beats R0 after the drift in 7–10 of 10
seeds but stays below its oracle version in most seeds (e.g. R1 on `gaussian_shift_abrupt`: 0.644 vs
0.980), so the timing of the response matters more than the cost of a misplaced one.

## R3 has no effect

R3 (recalibrating the global statistics used by the rule-creation criterion) behaves like R0 on every
stream and trigger. Under the oracle trigger its κ after the drift differs from R0 by less than 0.003
(median over seeds; Holm p ≥ 0.10 on the `gaussian_shift` streams, p = 1.0 on `gaussian_abrupt`), it is censored in all
10 seeds on `gaussian_shift_abrupt`, like R0, and 100 % of the rules it creates after an alarm are
removed in the same step. With ADWIN some differences of less than 0.01 in κ reach Holm p < 0.05
(e.g. `gaussian_recurring`, p = 0.012, δ = 0.12): detectable with 10 paired seeds but negligible in
size. The likely reason is that R3 only changes *whether* a rule is created, while in this model a
rule is created on almost every sample anyway; the cap still deletes it at once.

## Open points for the group

- Elec2 (seed 1 only, no test): κ 0.134 for R0, 0.303 for R2, 0.161 for R1; one sentence at most.
- `rbf_incremental` and `sea_none` have no alarms; mention them only in the setup.
- The κ-before column of Table I is a mean over all drift points of a run; on the recurring stream the
  second drift starts after the response to the first one, so it differs between variants there.
- Table III needs to be cut to the Gaussian streams by hand (or a filter in `analyze.py`), and Fig. 1–2
  should be regenerated after the `plots.py` fix below (alarm ticks of the R0 control removed).
