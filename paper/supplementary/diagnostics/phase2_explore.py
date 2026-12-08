"""Phase 2 exploration (seeds >= 100 only): does the model learn the concept before the drift?

For each (stream, seed, max_rules) it runs R0 with no trigger (R0 makes exactly the baseline's
predictions) and reports:
  kappa_pre   Cohen's kappa on the last 1000 samples before the first drift point
  kappa_post  kappa on the first 1000 samples after it;  drop = kappa_pre - kappa_post
  label_change  share of rows whose label differs between the two concepts (lockstep streams)
  create_rate rules created per sample;  merges per 1000 samples
  p1_spread   standard deviation of P(y=1) across rules, averaged over the last 1000 pre-drift
              samples (0 = every rule predicts the same class distribution: no specialisation)
  kW_pre      windowed kappa (W=500, as WS-C) at t = d-1
  kW_min_post minimum windowed kappa in [d, d+2000);  W_drop = kW_pre - kW_min_post
  recovery    samples after d until windowed kappa is back to >= 0.9 * kW_pre (NaN = never, in 3000)
  us_per_sample  wall-clock loop time per sample (parallel jobs: indicative only)

Usage (repo root):
  .\.venv\Scripts\python.exe paper/supplementary/diagnostics/phase2_explore.py OUT.csv STREAMS [MAX_RULES] [SEEDS]
  e.g. ... phase2_explore.py sweep.csv sea_abrupt,agrawal_abrupt 5,10,20,50 100,101,102
  Optional 5th argument: a JSON list of stream-parameter dicts to try (a grid), e.g.
  '[{"n_clusters": 2}, {"cluster_std": 0.04}]'.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.analysis.metrics import cohen_kappa, windowed_kappa  # noqa: E402
from src.proposed.factory import make_model  # noqa: E402
from src.utils.streams import make_stream  # noqa: E402

N = 10000
PRE = 1000


def label_change(name, seed, n, sp=None):
    """Share of rows whose label differs between concept A and concept B (same x)."""
    try:
        from src.utils import streams as S
        if name.startswith("gaussian"):
            _, ya, yb, _ = S.gaussian_concepts(seed, n, S._resolve_params(name, sp))
            return float((ya != yb).mean())
    except AttributeError:
        pass
    return np.nan


def one(job):
    name, seed, mr, sp = job
    s = make_stream(name, seed, N, "warmup", params=sp or None)
    params = {} if mr == 5 else {"max_rules": mr}
    m = make_model("R0", s.X.shape[1], s.n_classes, params)
    d = s.drift_points[0] if s.drift_points else N // 2
    y = s.y
    yh = np.empty(N, dtype=int)
    spreads = []
    t0 = time.perf_counter()
    for t in range(N):
        yh[t] = m.predict_one(s.X[t])
        m.learn_one(s.X[t], int(y[t]))
        if d - PRE <= t < d and t % 50 == 0 and m.n_rules_ > 1:
            p1 = np.array([r.class_probs()[1] for r in m.rules])
            spreads.append(p1.std())
    runtime = time.perf_counter() - t0
    ev = pd.Series([e["event"] for e in m.events], dtype=object)
    kpre = cohen_kappa(y[d - PRE:d], yh[d - PRE:d])
    kw = windowed_kappa(y, yh, 500)
    kw_pre, kw_min = float(kw[d - 1]), float(np.nanmin(kw[d:d + 2000]))
    back = np.flatnonzero(kw[d:d + 3000] >= 0.9 * kw_pre) if kw_pre > 0 else np.array([])
    # first return after the window has started to fall (skip the first W samples of overlap)
    back = back[back >= np.argmin(np.nan_to_num(kw[d:d + 2000], nan=9))] if back.size else back
    kpost = cohen_kappa(y[d:d + PRE], yh[d:d + PRE])
    return dict(
        stream=name, params=json.dumps(sp or {}, sort_keys=True), seed=seed, max_rules=mr,
        acc_pre=float((y[d - PRE:d] == yh[d - PRE:d]).mean()),
        kappa_pre=kpre, kappa_post=kpost, drop=kpre - kpost,
        label_change=label_change(name, seed, N, sp or None),
        kW_pre=kw_pre, kW_min_post=kw_min, W_drop=kw_pre - kw_min,
        recovery=float(back[0]) if back.size else np.nan,
        create_rate=float((ev == "create").sum()) / N,
        merges_per_1000=1000 * float((ev == "merge").sum()) / N,
        p1_spread=float(np.mean(spreads)) if spreads else np.nan,
        rules_end=m.n_rules_,
        us_per_sample=1e6 * runtime / N,
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    streams = sys.argv[2].split(",")
    mrs = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "5,10,20,50").split(",")]
    seeds = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "100,101,102").split(",")]
    assert min(seeds) >= 100, "exploration only on seeds >= 100"
    grid = json.loads(sys.argv[5]) if len(sys.argv) > 5 else [{}]
    jobs = [(s, sd, mr, sp) for s in streams for sp in grid for mr in mrs for sd in seeds]
    with ProcessPoolExecutor(max_workers=6) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs)))
    df.to_csv(out, index=False)
    cols = ["kappa_pre", "kW_pre", "kW_min_post", "W_drop", "recovery", "label_change", "create_rate",
            "merges_per_1000", "p1_spread", "rules_end", "us_per_sample"]
    pd.set_option("display.width", 250)
    keys = ["stream", "params", "max_rules"] if len(grid) > 1 else ["stream", "max_rules"]
    print(df.groupby(keys)[cols].mean().round(3).to_string())
