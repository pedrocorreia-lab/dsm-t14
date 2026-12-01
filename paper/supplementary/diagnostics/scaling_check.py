"""Phase 1a: warmup vs global scaling, R0 (= baseline predictions), exploration seeds only.

Run from the repo root:  .\.venv\Scripts\python.exe <this file>
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src.analysis.metrics import cohen_kappa  # noqa: E402
from src.proposed.factory import make_model  # noqa: E402
from src.utils.prequential import run_prequential  # noqa: E402
from src.utils.streams import make_stream  # noqa: E402
from src.utils.triggers import NoneTrigger  # noqa: E402

SEEDS = [100, 101, 102, 103, 104]
STREAMS = ["sea_abrupt", "agrawal_abrupt", "agrawal_gradual", "sea_recurring",
           "rbf_incremental", "sea_none"]
WARMUP_N = 500


def one(job):
    name, seed, scaling, n = job
    s = make_stream(name, seed, n, scaling)
    m = make_model("R0", s.X.shape[1], s.n_classes, {})
    out = run_prequential(m, s, NoneTrigger())
    y, yh = s.y, out["y_hat"]
    create_t = np.array([e["t"] for e in m.events if e["event"] == "create"], dtype=int)
    created = np.zeros(n, dtype=bool)
    created[create_t] = True
    post = np.arange(n) >= WARMUP_N
    X = s.X
    oor_cell = (X < 0) | (X > 1)
    oor_row = oor_cell.any(axis=1)
    excess = np.maximum(np.maximum(-X, X - 1), 0)
    row = dict(
        stream=name, seed=seed, scaling=scaling,
        acc=float((y == yh).mean()), kappa=cohen_kappa(y, yh),
        maj_share=float(max(y.mean(), 1 - y.mean())),
        pred_maj=float((yh == np.bincount(y).argmax()).mean()),
        create_rate=float(created.mean()),
        create_rate_post=float(created[post].mean()),
        pct_cells_oor=100 * float(oor_cell[post].mean()),
        pct_rows_oor=100 * float(oor_row[post].mean()),
        max_excess=float(excess[post].max()),
        create_rate_oor_rows=float(created[post & oor_row].mean()) if (post & oor_row).any() else np.nan,
        create_rate_in_rows=float(created[post & ~oor_row].mean()) if (post & ~oor_row).any() else np.nan,
        mean_rules=float(out["n_rules"].mean()),
        us_per_sample=1e6 * out["runtime_s"] / n,
    )
    if s.drift_points:
        d = s.drift_points[0]
        row["kappa_pre"] = cohen_kappa(y[d - 1000:d], yh[d - 1000:d])
        row["kappa_post"] = cohen_kappa(y[d:d + 1000], yh[d:d + 1000])
    return row


if __name__ == "__main__":
    jobs = [(st, sd, sc, 10000) for st in STREAMS for sd in SEEDS for sc in ("global", "warmup")]
    jobs += [("elec2", 100, sc, 45312) for sc in ("global", "warmup")]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("scaling_check.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["acc", "kappa", "kappa_pre", "kappa_post", "pred_maj", "create_rate_post",
            "pct_cells_oor", "pct_rows_oor", "max_excess", "create_rate_oor_rows",
            "create_rate_in_rows", "mean_rules", "us_per_sample"]
    print(df.groupby(["stream", "scaling"])[cols].mean().round(3).to_string())
