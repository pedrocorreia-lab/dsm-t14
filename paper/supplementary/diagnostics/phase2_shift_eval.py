"""Phase 2 (2026-12-01): label-swap vs group-shift drift, R0-R4 with ADWIN, max_rules=5.

Exploration seeds only (>= 100); nothing is tuned here. For each (stream, seed, variant):
  kappa_pre      Cohen's kappa on the last 1000 samples before the (first) drift point d
  kW_pre         windowed kappa (W=500, as WS-C) at d-1;  kW_min = its minimum in [d, d+2000)
  W_drop         kW_pre - kW_min
  recovery       samples from d until windowed kappa is back to >= 0.9 * kW_pre, searched after
                 the minimum (NaN = not within 3000 samples)
  kappa_2000     kappa over [d, d+2000): how good the model is right after the drift
  kappa_2nd      recurring streams only: kappa over [d2, d2+2000) after the return to concept A
  alarms, delay  ADWIN alarms in the run; samples from d to the first alarm at or after d
  created/removed  rule events in [d, d+1000)
  same_step      share of the rules created in [d, d+1000) removed in their creation step
  surv100        share of the rules created in [d, d+1000) still alive 100 samples later
Usage (repo root):
  .\.venv\Scripts\python.exe paper/supplementary/diagnostics/phase2_shift_eval.py OUT.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.analysis.metrics import cohen_kappa, windowed_kappa  # noqa: E402
from src.proposed.factory import make_model  # noqa: E402
from src.utils.prequential import run_prequential  # noqa: E402
from src.utils.streams import make_stream  # noqa: E402
from src.utils.triggers import make_trigger  # noqa: E402

N = 10000
SEEDS = [100, 101, 102, 103, 104]
STREAMS = ["gaussian_abrupt", "gaussian_shift_abrupt", "gaussian_shift_gradual",
           "gaussian_shift_recurring", "gaussian_recurring"]
VARIANTS = ["R0", "R1", "R2", "R3", "R4"]
REMOVALS = {"remove_cap", "prune", "reset_remove", "merge"}


def survival(events, d, horizon=1000):
    ev = pd.DataFrame(events)
    if ev.empty:
        return 0, 0, np.nan, np.nan
    win = ev[(ev.t >= d) & (ev.t < d + horizon)]
    created = win[win.event == "create"]
    removed = win[win.event.isin(REMOVALS)]
    if created.empty:
        return 0, len(removed), np.nan, np.nan
    rem = ev[ev.event.isin(REMOVALS)].groupby("rule_id").t.min()
    death = created.rule_id.map(rem)                 # NaN = never removed
    life = death - created.t.values
    same = float((life == 0).mean())
    surv = float(((life >= 100) | life.isna()).mean())
    return len(created), len(removed), same, surv


def one(job):
    name, seed, variant = job
    s = make_stream(name, seed, N, "warmup")
    m = make_model(variant, s.X.shape[1], s.n_classes, {})
    trig = make_trigger("adwin", {"delta": 0.002})
    t0 = time.perf_counter()
    out = run_prequential(m, s, trig)
    y, yh = s.y, out["y_hat"]
    d = s.drift_points[0]
    kw = windowed_kappa(y, yh, 500)
    kw_pre = float(kw[d - 1])
    seg = np.nan_to_num(kw[d:d + 2000], nan=9.0)
    i_min = int(np.argmin(seg))
    back = np.flatnonzero(kw[d + i_min:d + 3000] >= 0.9 * kw_pre) if kw_pre > 0 else np.array([])
    alarms = np.flatnonzero(out["alarm"])
    after = alarms[alarms >= d]
    created, removed, same, surv = survival(m.events, d)
    row = dict(
        stream=name, seed=seed, variant=variant,
        kappa_pre=cohen_kappa(y[d - 1000:d], yh[d - 1000:d]),
        kW_pre=kw_pre, kW_min=float(seg[i_min]), W_drop=kw_pre - float(seg[i_min]),
        recovery=float(i_min + back[0]) if back.size else np.nan,
        kappa_2000=cohen_kappa(y[d:d + 2000], yh[d:d + 2000]),
        alarms=len(alarms), delay=float(after[0] - d) if after.size else np.nan,
        created=created, removed=removed, same_step=same, surv100=surv,
        us_per_sample=1e6 * (time.perf_counter() - t0) / N,
    )
    if len(s.drift_points) > 1:
        d2 = s.drift_points[1]
        row["kappa_2nd"] = cohen_kappa(y[d2:d2 + 2000], yh[d2:d2 + 2000])
    return row


if __name__ == "__main__":
    jobs = [(st, sd, v) for st in STREAMS for v in VARIANTS for sd in SEEDS]
    assert min(SEEDS) >= 100
    with ProcessPoolExecutor(max_workers=6) as ex:
        df = pd.DataFrame(list(ex.map(one, jobs)))
    df.to_csv(sys.argv[1], index=False)
    pd.set_option("display.width", 250)
    cols = ["kappa_pre", "W_drop", "recovery", "kappa_2000", "kappa_2nd", "alarms", "delay",
            "created", "removed", "same_step", "surv100"]
    print(df.groupby(["stream", "variant"])[cols].mean().round(3).to_string())
