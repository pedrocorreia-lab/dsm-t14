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
