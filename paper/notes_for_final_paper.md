# Notes for the final paper

Points that must appear in the paper (or its supplementary material). Add to this list as we go.

## Elec2 and the `date` feature (decided 2026-12-01)

- `river.datasets.Elec2` has 8 features; the first, `date`, is a **monotone time stamp** (it rises
  from 0 to 1 over the whole file). It says *when* a sample was recorded, not anything about the
  electricity market, so it is not part of the concept.
- With min-max scaling fitted on the first 500 samples (warm-up, our main setting), `date` covers
  only about 10 days, so later values reach about 2262. The model uses Chebyshev distances, so this
  one feature dominates every distance: on seed 100, kappa falls from 0.133 to 0.001 and the model
  predicts the majority class on 99.8% of the samples.
- Without `date`, warm-up and whole-stream scaling give almost the same result (kappa 0.133 vs 0.136).
- Therefore: main (warm-up) runs drop `date`; the reproduction reference (whole-stream scaling)
  keeps it, exactly as in the original script. With whole-stream scaling `date` stays in [0,1]
  only because the scaler has seen the future.

## The gaussian_shift streams were designed to isolate the mechanism (decided 2026-12-01)

- Purpose: a drift that **cannot** be absorbed by the consequents, so that recovery requires new
  rules. It isolates the structural mechanism of H1 (new rules removed by the cap) and lets H2/H3
  be tested where structure matters. Say this openly: it is a designed scenario, not a benchmark.
- Geometry: before the drift, class 0 is a Gaussian group at (0.25, 0.25) and class 1 at
  (0.75, 0.75) (one diagonal of the square); after it, class 0 is at (0.25, 0.75) and class 1 at
  (0.75, 0.25) (the other diagonal). Each new group is at the same distance (Chebyshev, which the
  model uses, and Euclidean) from both old groups, so a rule centred on an old group gives the same
  activation to both new groups: no combination of the old rules' consequents can predict
  different classes for them. Both layouts span the same range per feature, so warm-up scaling
  fitted on the old layout keeps the new groups inside [0, 1].
- Exploration (seeds 100-104, R0 = baseline, max_rules=5): kappa 0.93 before the drift, about 0
  after it and until the end of the stream; 100% of the rules created after the drift are removed
  in their creation step.
- It must be shown **next to** the scenarios where the responses do not win: `gaussian_abrupt`
  (classes swap, P(x) unchanged: the forgetting factor 0.99 already recovers, R0 in ~900 samples),
  `sea_abrupt` / `agrawal_abrupt` (the baseline learns nothing before the drift, so there is
  nothing to recover; no response changes this) and `sea_none` (every alarm is false). R3 had no
  visible effect in any exploration scenario. The conclusion must not rest on gaussian_shift alone.
