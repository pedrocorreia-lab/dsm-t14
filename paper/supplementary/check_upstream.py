"""Supplementary material: reproducible evidence on the upstream code and its experimental setup.

Upstream: https://github.com/pdecampossouza/UnimNeuron-EvolvingNF, commit recorded in
src/baseline/UPSTREAM.md. Library: river 0.26.1 (requirements-lock.txt).

Run from the repo root (about 1 minute):
    .\\.venv\\Scripts\\python.exe -m paper.supplementary.check_upstream --out paper/supplementary/check_upstream_output.txt

The upstream experiment script is read (never executed) from a clone of the upstream repository
at the recorded commit. Pass --upstream DIR to use an existing clone; otherwise the script clones
it into a temporary folder (needs git and internet access).

Sections (each prints what was checked and the evidence):
  A  ConceptDrift_Agrawal: the two sides of the drift use the same classification function.
  B  RandomRBFDrift(): default change_speed = 0, the centroids do not move.
  C  exp_sota_comparison.py imports a module that is not distributed with the repository.
  D  Min-max scaling over the whole stream vs. over a warm-up prefix (information from the future).
  E  river's ConceptDriftStream raises OverflowError for an abrupt drift (width=1).
  F  Keyword arguments passed to the Safe model that the class does not use.
  G  With max_rules=5, rule merging cannot take place (min_rules_for_merge=5).
  H  Reproduction of the reported Safe-model accuracies, with kappa and the majority-class share.
"""
from __future__ import annotations

import argparse
import ast
import io
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import river
from river import datasets
from river.datasets import synth

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.analysis.metrics import cohen_kappa  # noqa: E402
from src.proposed.adapters import BaselineAdapter  # noqa: E402
from src.proposed.factory import make_model  # noqa: E402
from src.utils.prequential import run_prequential  # noqa: E402
from src.utils.streams import make_stream  # noqa: E402
from src.utils.triggers import make_trigger  # noqa: E402

UPSTREAM_URL = "https://github.com/pdecampossouza/UnimNeuron-EvolvingNF"
AGRAWAL_KEYS = ["salary", "commission", "age", "elevel", "car", "zipcode", "hvalue", "hyears", "loan"]


def upstream_commit() -> str:
    for line in (REPO / "src/baseline/UPSTREAM.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("- Commit:"):
            return line.split("`")[1]
    raise RuntimeError("commit not found in src/baseline/UPSTREAM.md")


def get_upstream(path: str | None) -> Path:
    if path:
        p = Path(path)
        if not (p / "exp_sota_comparison.py").is_file():
            raise FileNotFoundError(f"{p} is not a clone of {UPSTREAM_URL}")
        return p
    tmp = Path(tempfile.mkdtemp()) / "upstream"
    subprocess.run(["git", "clone", "-q", UPSTREAM_URL, str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "checkout", "-q", upstream_commit()], check=True)
    return tmp


def header(title: str) -> None:
    print("\n" + "=" * 90 + f"\n{title}\n" + "=" * 90)


# --------------------------------------------------------------------------------------------
def section_a(n: int = 20000) -> None:
    header("A. ConceptDrift_Agrawal (exp_sota_comparison.py): same concept on both sides")
    stream = synth.ConceptDriftStream(stream=synth.Agrawal(seed=1), drift_stream=synth.Agrawal(seed=2),
                                      seed=42, position=2500, width=1000)
    print("Construction (as in the upstream script): ConceptDriftStream(stream=Agrawal(seed=1), "
          "drift_stream=Agrawal(seed=2), seed=42, position=2500, width=1000)")
    print(f"classification_function before / after the drift: {stream.stream.classification_function}"
          f" / {stream.drift_stream.classification_function}")
    fns = synth.Agrawal()._classification_functions
    same0, diff2 = 0, 0
    for x, y in __import__("itertools").islice(iter(stream), n):
        args = [x[k] for k in AGRAWAL_KEYS]
        same0 += int(fns[0](*args) == y)
        diff2 += int(fns[2](*args) != fns[0](*args))
    print(f"Over the first {n} samples: the label equals classification function 0 applied to x in "
          f"{same0}/{n} samples ({100 * same0 / n:.1f}%), before AND after the drift point.")
    print("The seed only changes which x are sampled, so P(y|x) is identical before and after the drift.")
    print(f"For comparison, classification function 2 (used in our agrawal_* streams) gives a different "
          f"label for {100 * diff2 / n:.1f}% of the same x.")


def section_b(n: int = 5000) -> None:
    header("B. RandomRBFDrift() (exp_sota_comparison.py): default change_speed = 0.0")
    gen = synth.RandomRBFDrift(seed_model=1, seed_sample=1)   # upstream passes no seed; fixed here
    print(f"RandomRBFDrift() defaults: change_speed = {gen.change_speed}, "
          f"n_drift_centroids = {gen.n_drift_centroids}")
    it = iter(gen)
    next(it)
    start = np.array([c.centre for c in gen.centroids])
    for _ in range(n - 1):
        next(it)
    end = np.array([c.centre for c in gen.centroids])
    print(f"Largest movement of any centroid coordinate over {n} samples: {np.abs(end - start).max():.3g}")
    gen2 = synth.RandomRBFDrift(seed_model=1, seed_sample=1, change_speed=0.0001)
    it2 = iter(gen2)
    next(it2)
    s2 = np.array([c.centre for c in gen2.centroids])
    for _ in range(n - 1):
        next(it2)
    e2 = np.array([c.centre for c in gen2.centroids])
    print(f"Same with change_speed = 0.0001 (our rbf_incremental): {np.abs(e2 - s2).max():.3g}")


def section_c(up: Path) -> None:
    header("C. exp_sota_comparison.py imports a module that is not in the repository")
    src = (up / "exp_sota_comparison.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:   # top-level statements only: these run on import
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            if mod and mod.startswith("enfs_uni0"):
                print(f"line {node.lineno}: top-level `{ast.get_source_segment(src, node)}` "
                      "(not inside try/except, so it runs whenever the script runs)")
    found = sorted(p.name for p in up.rglob("enfs_uni0*"))
    print(f"Files named enfs_uni0* in the repository: {found or 'none'}")
    r = subprocess.run([sys.executable, "-I", "-c", "import enfs_uni0_evolving"],
                       capture_output=True, text=True, cwd=str(up))
    print("Importing it with the project environment, from the repository folder:",
          (r.stderr.strip().splitlines() or ["(no error)"])[-1])
    print("We therefore did not run the script; we reuse its dataset definitions and the Safe-model "
          "settings (max_rules=5, tau_merge=0.62) and reimplement the prequential loop (section H).")


def section_d() -> None:
    header("D. Min-max scaling over the whole stream (upstream) vs. over a warm-up prefix (ours)")
    print("Upstream: X_scaled = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0)) over all n "
          "samples, before the prequential loop: the scaling of sample t uses samples t+1..n.")
    g = make_stream("elec2", 1, 10000, "global")
    w = make_stream("elec2", 1, 10000, "warmup")
    names = ["date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]
    print("Elec2, first 10000 samples (upstream length): share of post-warm-up values outside [0,1] "
          "with warm-up scaling (first 500 samples), and the largest value:")
    for j, nm in enumerate(names):
        col = w.X[500:, j]
        print(f"  {nm:10s} outside: {100 * ((col < 0) | (col > 1)).mean():5.1f}%   max: {col.max():9.2f}")
    print("`date` is a monotone time stamp: under warm-up scaling it grows far beyond 1. With whole-stream "
          "scaling it stays in [0,1] only because the scaler has seen the future. Our main runs use "
          "warm-up scaling and drop `date` (docs/DECISIONS.md, 2026-12-01).")
    print(f"global-scaled date at t=500 / t=9999: {g.X[500, 0]:.3f} / {g.X[9999, 0]:.3f}")


def section_e() -> None:
    header("E. river ConceptDriftStream with an abrupt drift (width=1)")
    s = synth.ConceptDriftStream(stream=synth.SEA(variant=0, seed=1), drift_stream=synth.SEA(variant=2, seed=1),
                                 seed=1, position=5000, width=1)
    got = 0                       # samples obtained before the error
    try:
        for _ in s:
            got += 1
            if got >= 10000:
                break
        print("no error (river behaviour changed)")
    except OverflowError as e:
        print(f"river {river.__version__}: OverflowError after {got} samples "
              f"(position=5000, width=1): {e}")
        print("Cause: math.exp(-4 * (t - position) / width) is evaluated without clipping; with width=1 the "
              "exponent exceeds the float range. Our streams use our own relabelling with a clipped sigmoid "
              "(src/utils/streams.py).")


def section_f(up: Path) -> None:
    header("F. Keyword arguments passed to the Safe model that the class does not use")
    src = (up / "exp_sota_comparison.py").read_text(encoding="utf-8")
    i = src.index("model = EvolvingNeuroFuzzyUnimSafe(")
    print(src[i:src.index(")", i) + 1])
    import inspect
    from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe as Safe
    params = set(inspect.signature(Safe.__init__).parameters)
    for kw in ["safe_threshold", "min_firing_for_update", "drift_sensitivity"]:
        print(f"  {kw}: {'a parameter' if kw in params else 'not a parameter (absorbed by **kwargs, never read)'}")
    s = make_stream("sea_abrupt", 100, 3000, "global")
    preds = []
    for kw in ({}, {"safe_threshold": 0.07, "min_firing_for_update": 0.05, "drift_sensitivity": 0.35}):
        a = BaselineAdapter(3, 2, **kw)
        p = []
        for x, y in zip(s.X, s.y):
            p.append(a.predict_one(x))
            a.learn_one(x, int(y))
        preds.append(p)
    print(f"Predictions with and without these three arguments identical on 3000 samples: {preds[0] == preds[1]}")


def section_g() -> None:
    header("G. Rule merging with max_rules=5")
    from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe as Safe
    import inspect
    p = inspect.signature(Safe.__init__).parameters
    print(f"Defaults: min_rules_for_merge = {p['min_rules_for_merge'].default}, "
          f"min_support_for_merge = {p['min_support_for_merge'].default}")
    print("_maybe_merge_last_rule() returns at once if n_rules <= min_rules_for_merge. It is called right "
          "after _create_rule(), which already enforced max_rules: with max_rules=5 there are then exactly "
          "5 rules, so the merge step (and tau_merge) cannot act. A new rule also has support 1 < 10.")
    for mr in (5, 10):
        s = make_stream("sea_abrupt", 100, 10000, "warmup")
        m = make_model("R0", 3, 2, {} if mr == 5 else {"max_rules": mr})
        run_prequential(m, s, make_trigger("none"))
        ev = [e["event"] for e in m.events]
        print(f"  sea_abrupt seed 100, max_rules={mr}: {ev.count('create')} rules created, {ev.count('merge')} merges")


# Published values: results_exp/exp_stream_summary.tex at the upstream commit (complete mode).
REPORTED = [("Elec2_real", 10000, 0.591), ("Agrawal_synth", 20000, 0.673),
            ("ConceptDrift_Agrawal", 20000, 0.672), ("Sine_synth", 40000, 0.560),
            ("Bananas_real", 5000, 0.541), ("Phishing_real", 1250, 0.549)]


def _upstream_run(spec):
    """The upstream pipeline (load_stream_to_numpy, min_max_scale, prequential_nf_generic),
    reimplemented: labels numbered by first appearance, whole-stream min-max, y_hat = 0 at t = 0."""
    name, n, reported = spec
    ds = {"Elec2_real": datasets.Elec2, "Phishing_real": datasets.Phishing, "Bananas_real": datasets.Bananas,
          "Agrawal_synth": lambda: synth.Agrawal(seed=42), "Sine_synth": lambda: synth.Sine(seed=42),
          "ConceptDrift_Agrawal": lambda: synth.ConceptDriftStream(
              stream=synth.Agrawal(seed=1), drift_stream=synth.Agrawal(seed=2), seed=42,
              position=2500, width=1000)}[name]()
    X, Y, keys = [], [], None
    for i, (x, yy) in enumerate(ds):
        if i >= n:
            break
        keys = keys or list(x)
        X.append([x[k] for k in keys])
        Y.append(yy)
    X = np.asarray(X, float)
    labels = list(dict.fromkeys(Y))
    y = np.array([labels.index(v) for v in Y], int)
    lo, hi = X.min(0), X.max(0)
    den = np.where(hi - lo == 0, 1.0, hi - lo)
    X = (X - lo) / den
    m = BaselineAdapter(X.shape[1], len(labels)).model          # max_rules=5, tau_merge=0.62
    yh = np.zeros(len(y), int)
    for t in range(len(y)):
        yh[t] = 0 if t == 0 else int(m.predict(X[t:t + 1])[0])
        m.partial_fit(X[t:t + 1], np.array([y[t]]))
    maj = np.bincount(y).argmax()
    return (name, len(y), reported, float((yh == y).mean()), cohen_kappa(y, yh),
            float((y == maj).mean()), float((yh == maj).mean()))


def section_h() -> None:
    header("H. Reproduction of the reported Safe-model accuracies (max_rules=5, tau_merge=0.62)")
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(_upstream_run, REPORTED))
    print(f"{'dataset':22s} {'n':>6s} {'reported':>9s} {'ours':>6s} {'kappa':>6s} {'majority':>9s} {'pred.maj':>9s}")
    for name, n, rep, acc, k, maj, pm in rows:
        print(f"{name:22s} {n:6d} {rep:9.3f} {acc:6.3f} {k:6.3f} {maj:9.3f} {pm:9.3f}")
    print("reported = final prequential accuracy in results_exp/exp_stream_summary.tex; kappa, majority "
          "(share of the most frequent class) and pred.maj (share of predictions equal to it) are not "
          "reported upstream and are added here.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--upstream", help="existing clone of the upstream repository")
    ap.add_argument("--out", type=Path, help="also write the output to this text file")
    args = ap.parse_args()
    up = get_upstream(args.upstream)
    buf = io.StringIO()

    class Tee:
        def write(self, s):
            sys.__stdout__.write(s)
            buf.write(s)

        def flush(self):
            sys.__stdout__.flush()

    with redirect_stdout(Tee()):
        print(f"river {river.__version__}, numpy {np.__version__}, Python {sys.version.split()[0]}")
        print(f"upstream {UPSTREAM_URL} @ {upstream_commit()}")
        section_a(); section_b(); section_c(up); section_d(); section_e()
        section_f(up); section_g(); section_h()
    if args.out:
        args.out.write_text(buf.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
