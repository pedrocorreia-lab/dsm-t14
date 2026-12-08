"""Phase 2, step 0: why does the baseline create a rule on ~95% of samples and get kappa ~ 0?

Read-only with respect to src/baseline: we only READ the model state before each update and
re-evaluate the branch condition of _update_one (lines 239-270 of ENF_UnimNeuron_Safe.py).
Run from the repo root with the venv python.
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from river import datasets
from river.datasets import synth

sys.path.insert(0, str(Path.cwd()))
from src.analysis.metrics import cohen_kappa  # noqa: E402
from src.proposed.adapters import BaselineAdapter  # noqa: E402
from src.utils.streams import make_stream  # noqa: E402


def branch_of(m, x):
    """Which branch of _update_one will sample x take, given the current state of model m?"""
    if m.K == 0:
        return "first_sample"
    t = m.K + 1
    gm = (m.global_mean * (t - 1) + x) / t
    gx2 = (m.global_X2 * (t - 1) + float(np.sum(x ** 2))) / t
    sig = np.sqrt(max(2.0 * (gx2 - float(np.sum(gm ** 2))), 1e-12)) / 2.0
    if m.n_rules_ == 0:
        return "no_rules"
    C = np.stack([r.center for r in m.rules])
    dc = np.max(np.abs(C - gm), axis=1)
    dx = float(np.max(np.abs(x - gm)))
    if dc.min() > dx:
        return "create: x closer to mean than every centre"
    if dc.max() < dx:
        return "create: x farther from mean than every centre"
    V = float(np.min(np.max(np.abs(C - x), axis=1)))
    return "create: nearest centre farther than SIGMAg" if V >= sig else "update nearest rule"


def trace(X, y, max_rules=5, label=""):
    """Prequential run of the untouched baseline, recording branch, survival and consequents."""
    a = BaselineAdapter(X.shape[1], int(y.max()) + 1, max_rules=max_rules)
    m = a.model
    branches, yh = Counter(), np.empty(len(y), dtype=int)
    survived, ids_before = 0, None
    merges = 0
    for t in range(len(y)):
        yh[t] = a.predict_one(X[t])
        b = branch_of(m, X[t])
        branches[b] += 1
        before = [id(r) for r in m.rules]
        n_before = m.n_rules_
        a.learn_one(X[t], int(y[t]))
        after = [id(r) for r in m.rules]
        if b.startswith("create") and m.rules and id(m.rules[-1]) not in before:
            survived += 1  # the newly created object is still in the rule base after the step
        if b.startswith("create") and len(after) < n_before + 1 and set(after) <= set(before) and n_before < (max_rules or 10**9):
            merges += 1
    n = len(y)
    maj = np.bincount(y).argmax()
    probs = np.array([r.class_probs() for r in m.rules])
    return dict(
        label=label, n=n, max_rules=max_rules,
        acc=float((yh == y).mean()), kappa=cohen_kappa(y, yh),
        maj_share=float((y == maj).mean()), pred_majority=float((yh == maj).mean()),
        create_rate=sum(v for k, v in branches.items() if k.startswith("create")) / n,
        branches={k: round(v / n, 3) for k, v in branches.most_common()},
        new_rule_kept_in_its_step=survived / max(1, sum(v for k, v in branches.items() if k.startswith("create"))),
        final_supports=[int(r.support) for r in m.rules],
        final_rule_P_class1=np.round(probs[:, 1], 2).tolist() if probs.shape[1] > 1 else None,
    )


def two_gaussians(seed, n=4000, sep=6.0, d=2):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, d)) + sep * y[:, None]
    X = (X - X.min(0)) / (X.max(0) - X.min(0))  # global min-max, as upstream
    return X, y


# ---------- upstream pipeline (copied logic of exp_sota_comparison.py, lines 349-402, 460-512)
def upstream_load(ds, n_max):
    X, Y = [], []
    it = iter(ds)
    x0, y0 = next(it)
    keys = list(x0)
    X.append([x0[k] for k in keys]); Y.append(y0)
    for i, (x, yy) in enumerate(it, start=1):
        if i >= n_max:
            break
        X.append([x[k] for k in keys]); Y.append(yy)
    X = np.asarray(X, float)
    labs = list(dict.fromkeys(Y))                      # label order of first appearance
    y = np.array([labs.index(v) for v in Y], int)
    lo, hi = X.min(0), X.max(0)
    den = hi - lo; den[den == 0] = 1.0
    return (X - lo) / den, y


def upstream_run(name_n):
    name, n, reported = name_n
    ds = {
        "Elec2_real": lambda: datasets.Elec2(),
        "Phishing_real": lambda: datasets.Phishing(),
        "Bananas_real": lambda: datasets.Bananas(),
        "Agrawal_synth": lambda: synth.Agrawal(seed=42),
        "ConceptDrift_Agrawal": lambda: synth.ConceptDriftStream(
            stream=synth.Agrawal(seed=1), drift_stream=synth.Agrawal(seed=2), seed=42,
            position=2500, width=1000),
        "Sine_synth": lambda: synth.Sine(seed=42),
    }[name]()
    X, y = upstream_load(ds, n)
    m = BaselineAdapter(X.shape[1], len(np.unique(y)), max_rules=5).model
    yh = np.zeros(len(y), int)
    for t in range(len(y)):
        yh[t] = 0 if t == 0 else int(m.predict(X[t:t + 1])[0])   # upstream: y_hat=0 at t=0
        m.partial_fit(X[t:t + 1], np.array([y[t]]))
    acc_cum = np.cumsum(yh == y) / np.arange(1, len(y) + 1)
    maj = np.bincount(y).argmax()
    return dict(dataset=name, n=len(y), reported_acc_final=reported,
                our_acc_final=round(float(acc_cum[-1]), 3), acc_mean=round(float(acc_cum.mean()), 3),
                kappa=round(cohen_kappa(y, yh), 3), majority_share=round(float((y == maj).mean()), 3),
                pred_majority=round(float((yh == maj).mean()), 3))


def job(spec):
    kind = spec[0]
    if kind == "trace":
        _, name, seed, mr = spec
        s = make_stream(name, seed, 10000, "warmup")
        return trace(s.X, s.y, mr, f"{name} s{seed}")
    if kind == "gauss":
        _, seed, mr = spec
        X, y = two_gaussians(seed)
        return trace(X, y, mr, f"2 gaussians s{seed}")
    return upstream_run(spec[1:])


if __name__ == "__main__":
    specs = [("trace", "sea_abrupt", 100, 5), ("trace", "agrawal_abrupt", 100, 5)]
    specs += [("gauss", s, mr) for s in (100, 101) for mr in (5, None)]
    specs += [("up", "Elec2_real", 10000, 0.591), ("up", "Agrawal_synth", 20000, 0.673),
              ("up", "ConceptDrift_Agrawal", 20000, 0.672), ("up", "Sine_synth", 40000, 0.560),
              ("up", "Bananas_real", 5000, 0.541), ("up", "Phishing_real", 1250, 0.549)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(job, specs):
            print(r, flush=True)
