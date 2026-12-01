"""Preliminary kappa-based summary of the FINAL runs (seeds 1-10), with the recovery metrics frozen
in docs/DECISIONS.md on 2026-12-01 (before the final results were seen). WS-C will implement the
same definitions in src/analysis/; this script is only the first look.

Per run and drift point d (W = 500, H = 2000):
  L          = windowed kappa at d-1                (kappa over [d-W, d-1])
  drop       = L - min windowed kappa in [d, min(d+H, next))      next = next drift point or n
  recovery   = first t >= t_min with kappa_W(t) >= 0.9 L, minus d; 0 if never below 0.9 L;
               censored at next - d (flag) if never back; NaN if L <= 0 ("not learned")
  k_post     = kappa over [d, min(d+2000, next))
  k_pre1000  = kappa over [d-1000, d)
  created / same_step / surv100: rules created in [d, d+1000); share removed in their creation
               step; share alive 100 samples after creation (removal = remove_cap, merge, prune,
               reset_remove)

Usage (repo root):
  .\\.venv\\Scripts\\python.exe paper/supplementary/diagnostics/prelim_kappa_summary.py OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.analysis.metrics import cohen_kappa, windowed_kappa  # noqa: E402

W, H, FRAC = 500, 2000, 0.9
REMOVALS = {"remove_cap", "merge", "prune", "reset_remove"}
FOLDERS = {"main": "results/runs_warmup", "mr10": "results/runs_warmup_maxrules10",
           "mr20": "results/runs_warmup_maxrules20", "mr50": "results/runs_warmup_maxrules50",
           "timing": "results/runs_warmup_timing", "global": "results/runs_global"}


def drift_rows(run_dir: Path, folder: str) -> list[dict]:
    cfg = json.loads((run_dir / "config.json").read_text())
    summ = json.loads((run_dir / "summary.json").read_text())
    ps = pd.read_csv(run_dir / "per_sample.csv")
    ev = pd.read_csv(run_dir / "events.csv")
    y, yh = ps.y.to_numpy(), ps.y_hat.to_numpy()
    n = len(y)
    kw = windowed_kappa(y, yh, W)
    base = dict(folder=folder, stream=cfg["stream"], seed=cfg["seed"], variant=cfg["variant"],
                trigger=cfg["trigger"], max_rules=cfg["model_params"].get("max_rules", 5),
                git_dirty=cfg.get("git_dirty"), us_per_sample=summ["us_per_sample"],
                peak_mem_kb=summ["peak_mem_kb"], n_alarms=summ["n_alarms"],
                kappa_all=cohen_kappa(y[W:], yh[W:]),
                created_per_sample=float((ev.event == "create").sum()) / n if len(ev) else np.nan)
    dps = sorted(summ["drift_points"])
    if not dps:
        return [dict(base, drift_index=np.nan)]
    rem_t = ev[ev.event.isin(REMOVALS)].groupby("rule_id").t.min() if len(ev) else pd.Series(dtype=float)
    out = []
    for i, d in enumerate(dps):
        nxt = dps[i + 1] if i + 1 < len(dps) else n
        L = float(kw[d - 1])
        seg = kw[d:min(d + H, nxt)]
        t_min = d + int(np.nanargmin(seg))
        row = dict(base, drift_index=i, d=d, L=L, k_pre1000=cohen_kappa(y[d - 1000:d], yh[d - 1000:d]),
                   k_post=cohen_kappa(y[d:min(d + 2000, nxt)], yh[d:min(d + 2000, nxt)]),
                   drop=np.nan, recovery=np.nan, censored=False, not_learned=L <= 0)
        if L > 0:
            row["drop"] = L - float(kw[t_min])
            if kw[t_min] >= FRAC * L:
                row["recovery"] = 0.0
            else:
                back = np.flatnonzero(kw[t_min:nxt] >= FRAC * L)
                if back.size:
                    row["recovery"] = float(t_min + back[0] - d)
                else:
                    row["recovery"], row["censored"] = float(nxt - d), True
        alarms = np.array(summ["alarm_ts"], dtype=int)
        after = alarms[(alarms >= d) & (alarms < nxt)]
        row["delay"] = float(after[0] - d) if after.size else np.nan
        if len(ev):
            c = ev[(ev.event == "create") & (ev.t >= d) & (ev.t < d + 1000)]
            life = c.rule_id.map(rem_t) - c.t.to_numpy()
            row.update(created=len(c), same_step=float((life == 0).mean()) if len(c) else np.nan,
                       surv100=float(((life >= 100) | life.isna()).mean()) if len(c) else np.nan)
        out.append(row)
    return out


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder, path in FOLDERS.items():
        for rd in sorted(Path(path).iterdir()):
            if rd.is_dir() and (rd / "summary.json").exists():
                rows += drift_rows(rd, folder)
    df = pd.DataFrame(rows)
    df.to_csv(out / "prelim_kappa_per_run.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 500)

    main_ = df[(df.folder == "main") & (df.drift_index == 0)]
    g = main_[main_.stream.str.startswith("gaussian")]
    t1 = g.groupby(["stream", "trigger", "variant"]).agg(
        L=("L", "mean"), k_post=("k_post", "mean"), drop=("drop", "mean"),
        recovery=("recovery", "median"), censored=("censored", "sum"), k_pre1000=("k_pre1000", "mean"),
        delay=("delay", "median")).round(3)
    print("\n### Gaussian streams, first drift: mean kappa, median recovery (n censored of 10)\n")
    print(t1.to_string())
    rec = main_[(main_.stream == "gaussian_shift_recurring")]
    sec = df[(df.folder == "main") & (df.stream.str.endswith("recurring")) & (df.drift_index == 1)]
    print("\n### Recurring streams, return to concept A (second drift): mean k_post\n")
    print(sec.groupby(["stream", "trigger", "variant"]).k_post.mean().round(3).unstack("variant").to_string())

    h1 = main_[main_.stream.isin(["sea_abrupt", "agrawal_abrupt"])]
    print("\n### H1, sea/agrawal (ADWIN): kappa, rules created after the drift, survival\n")
    print(h1.groupby(["stream", "variant"]).agg(k_pre=("k_pre1000", "mean"), k_post=("k_post", "mean"),
          created=("created", "mean"), same_step=("same_step", "mean"), surv100=("surv100", "mean"))
          .round(3).to_string())
    sn = df[(df.folder == "main") & (df.stream == "sea_none")]
    print("\n### sea_none (all alarms false): kappa over the whole stream, alarms\n")
    print(sn.groupby("variant").agg(kappa=("kappa_all", "mean"), alarms=("n_alarms", "mean")).round(3).to_string())
    el = df[(df.folder == "main") & (df.stream == "elec2")]
    print("\n### elec2 (seed 1): kappa after warm-up, alarms\n")
    print(el.set_index("variant")[["kappa_all", "n_alarms"]].round(3).to_string())

    mr = df[df.folder.isin(["main", "mr10", "mr20", "mr50"]) & (df.drift_index == 0)
            & df.variant.isin(["R0", "R1", "R2"]) & (df.trigger == "adwin")
            & df.stream.isin(["gaussian_shift_abrupt", "sea_abrupt", "agrawal_abrupt"])]
    mr = mr[~((mr.stream != "gaussian_shift_abrupt") & (mr.variant != "R0"))]
    print("\n### max_rules (ADWIN): kappa before/after, created per sample, survival, us/sample\n")
    print(mr.groupby(["stream", "variant", "max_rules"]).agg(
        k_pre=("k_pre1000", "mean"), k_post=("k_post", "mean"), recovery=("recovery", "median"),
        censored=("censored", "sum"), created_ps=("created_per_sample", "mean"),
        surv100=("surv100", "mean"), us=("us_per_sample", "mean")).round(3).to_string())
    tm = df[df.folder == "timing"].groupby(["stream", "variant"]).agg(
        us=("us_per_sample", "mean"), us_sd=("us_per_sample", "std"), mem_kb=("peak_mem_kb", "mean"))
    print("\n### Runtime (--jobs 1, timing subset, seeds 1-3)\n")
    print(tm.round(1).to_string())
    gl = df[df.folder == "global"].groupby("stream").agg(kappa=("kappa_all", "mean"))
    print("\n### Global-scaling reference (baseline): kappa after warm-up rows\n")
    print(gl.round(3).to_string())
    print(f"\nRuns read: {df.groupby('folder')[['stream', 'seed', 'variant', 'trigger']].apply(lambda x: len(x.drop_duplicates())).to_dict()}")
    print(f"git_dirty values: {df.git_dirty.value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
