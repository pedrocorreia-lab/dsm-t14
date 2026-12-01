"""Evidence for the supplementary material: issues found in the upstream repository
(pdecampossouza/UnimNeuron-EvolvingNF) and in its use of river, each one reproduced here.

    .\\.venv\\Scripts\\python.exe -m src.utils.upstream_checks --out results/upstream_checks.md

Every check returns a dict with a short title, the measured numbers and ``holds`` (True when
the issue is confirmed on this machine). Nothing here edits src/baseline/: the original class
is only imported and run. Checks that need random data use tuning seeds (>= 100), never the
final-result seeds.

Checks
------
1. agrawal_same_concept   upstream ConceptDrift_Agrawal switches Agrawal(seed=1) ->
                          Agrawal(seed=2) with classification_function=0 on both sides:
                          a classifier trained before the "drift" is just as accurate after it.
2. rbf_default_no_drift   RandomRBFDrift() keeps change_speed=0.0: the centroids never move.
3. conceptdriftstream_overflow
                          river 0.26.1 ConceptDriftStream(width=1) raises OverflowError for a
                          drift at a realistic position, so it cannot build an abrupt drift.
4. swallowed_kwargs       the extra keyword arguments that exp_sota_comparison.py passes to the
                          Safe model are absorbed by **kwargs and change nothing.
5. global_scaling_leak    min-max over the whole stream: the scaled value of an early sample
                          depends on samples that arrive later (future information).
6. rng_unused             the model creates self.rng but never uses it: random_state has no
                          effect, the model is deterministic.
7. majority_class         on SEA and Agrawal the model only predicts the majority class
                          (kappa ~ 0) while a standard online learner (Hoeffding tree) learns
                          the concept. Two separated Gaussian blobs are shown for contrast: with
                          max_rules=5 the model learns them only on some seeds, with 20 rules
                          it learned them on every tuning seed we tried.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
from pathlib import Path

import numpy as np
from river import tree
from river.datasets import synth

from src.baseline.ENF_UnimNeuron_Safe import EvolvingNeuroFuzzyUnimSafe
from src.utils.streams import make_stream

REPO_ROOT = Path(__file__).resolve().parents[2]
TUNING_SEED = 101

# exp_sota_comparison.py passes these to the Safe model on top of max_rules and tau_merge
# (CLAUDE.md section 2). The values below are arbitrary: the point is that NO value matters.
SWALLOWED = {"safe_threshold": 0.9, "min_firing_for_update": 0.9, "drift_sensitivity": 10.0}


def _kappa(y: np.ndarray, p: np.ndarray) -> float:
    """Cohen's kappa: 0 = no better than guessing with the observed class frequencies."""
    acc = float(np.mean(y == p))
    pe = sum(float(np.mean(y == c) * np.mean(p == c)) for c in np.unique(np.r_[y, p]))
    return 0.0 if pe >= 1.0 else (acc - pe) / (1.0 - pe)


def _river_arrays(dataset, n: int) -> tuple[list[dict], np.ndarray]:
    X, y = [], []
    for x, label in itertools.islice(iter(dataset), n):
        X.append(x)
        y.append(int(label))
    return X, np.asarray(y, dtype=int)


def _enf_prequential(X: np.ndarray, y: np.ndarray, max_rules: int = 5, **kwargs) -> np.ndarray:
    """Test-then-train predictions of the ORIGINAL class (max_rules=5, tau_merge=0.62)."""
    model = EvolvingNeuroFuzzyUnimSafe(
        n_features=X.shape[1], n_classes=2, max_rules=max_rules, tau_merge=0.62, **kwargs
    )
    preds = np.empty(len(y), dtype=int)
    for t in range(len(y)):
        preds[t] = int(model.predict(X[t : t + 1])[0])
        model.partial_fit(X[t : t + 1], y[t : t + 1])
    return preds


# --------------------------------------------------------------------------------------
def check_agrawal_same_concept(n: int = 5000) -> dict:
    """Train a Hoeffding tree on Agrawal(fn 0, seed 1); test it, without further training,
    on unseen data from (a) the same generator, (b) the upstream 'drifted' generator
    Agrawal(fn 0, seed 2) and (c) a real concept change, Agrawal(fn 2)."""
    model = tree.HoeffdingTreeClassifier()
    X_train, y_train = _river_arrays(synth.Agrawal(classification_function=0, seed=1), n)
    for x, label in zip(X_train, y_train):
        model.learn_one(x, int(label))

    def accuracy(dataset, skip: int = 0) -> float:
        X, y = _river_arrays(dataset, skip + n)
        preds = [int(model.predict_one(x) or 0) for x in X[skip:]]
        return float(np.mean(np.asarray(preds) == y[skip:]))

    same = accuracy(synth.Agrawal(classification_function=0, seed=1), skip=n)  # unseen rows
    upstream = accuracy(synth.Agrawal(classification_function=0, seed=2))
    real = accuracy(synth.Agrawal(classification_function=2, seed=2))
    return {
        "title": "Upstream ConceptDrift_Agrawal has no concept change",
        "numbers": {"acc_same_generator": same, "acc_upstream_after_drift": upstream,
                    "acc_real_change_fn0_to_fn2": real},
        # No concept change: the old model is as good after the "drift" as before it.
        "holds": abs(same - upstream) < 0.02 and real < upstream - 0.2,
    }


def check_rbf_default_no_drift(n: int = 2000) -> dict:
    def displacement(**kwargs) -> float:
        gen = synth.RandomRBFDrift(seed_model=TUNING_SEED, seed_sample=TUNING_SEED, **kwargs)
        it = iter(gen)
        next(it)
        start = np.array([c.centre for c in gen.centroids], dtype=float)
        for _ in range(n - 1):
            next(it)
        end = np.array([c.centre for c in gen.centroids], dtype=float)
        return float(np.linalg.norm(end - start, axis=1).mean())

    default = displacement()
    moving = displacement(change_speed=0.0001)
    return {
        "title": "RandomRBFDrift() with the default change_speed=0.0 does not drift",
        "numbers": {"centroid_shift_default": default, "centroid_shift_speed_1e-4": moving,
                    "default_change_speed": synth.RandomRBFDrift().change_speed},
        "holds": default == 0.0 and moving > 0.0,
    }


def check_conceptdriftstream_overflow() -> dict:
    results = {}
    for position in (150, 5000):
        cds = synth.ConceptDriftStream(
            synth.SEA(variant=0, seed=TUNING_SEED), synth.SEA(variant=2, seed=TUNING_SEED),
            position=position, width=1, seed=TUNING_SEED,
        )
        try:
            list(itertools.islice(iter(cds), position + 10))
            results[f"position_{position}"] = "ok"
        except OverflowError as exc:
            results[f"position_{position}"] = f"OverflowError: {exc}"
    return {
        "title": "river ConceptDriftStream(width=1) overflows for a drift at a realistic position",
        "numbers": results,
        "holds": results["position_150"] == "ok" and results["position_5000"].startswith("Overflow"),
    }


def check_swallowed_kwargs(n: int = 1000) -> dict:
    s = make_stream("sea_none", TUNING_SEED, n, "global")
    plain = _enf_prequential(s.X, s.y)
    with_extra = _enf_prequential(s.X, s.y, **SWALLOWED)
    accepted = set(inspect.signature(EvolvingNeuroFuzzyUnimSafe.__init__).parameters)
    return {
        "title": "exp_sota_comparison.py arguments safe_threshold, min_firing_for_update, "
                 "drift_sensitivity have no effect",
        "numbers": {"named_in_signature": sorted(set(SWALLOWED) & accepted),
                    "predictions_differ_on": int(np.sum(plain != with_extra))},
        "holds": not (set(SWALLOWED) & accepted) and np.array_equal(plain, with_extra),
    }


def check_global_scaling_leak() -> dict:
    short = make_stream("sea_none", TUNING_SEED, 500, "global")
    long = make_stream("sea_none", TUNING_SEED, 10000, "global")
    warm_short = make_stream("sea_none", TUNING_SEED, 500, "warmup", {"warmup_n": 500})
    warm_long = make_stream("sea_none", TUNING_SEED, 10000, "warmup", {"warmup_n": 500})
    diff_global = float(np.abs(short.X - long.X[:500]).max())
    diff_warmup = float(np.abs(warm_short.X - warm_long.X[:500]).max())
    return {
        "title": "Global min-max scaling uses future samples",
        "numbers": {"max_change_first_500_rows_global": diff_global,
                    "max_change_first_500_rows_warmup": diff_warmup},
        # The first 500 rows change when more rows are added later, but only with "global".
        "holds": diff_global > 0.0 and diff_warmup == 0.0,
    }


def check_rng_unused(n: int = 1000) -> dict:
    source = inspect.getsource(EvolvingNeuroFuzzyUnimSafe)
    uses = source.count("self.rng")
    s = make_stream("sea_none", TUNING_SEED, n, "global")
    a = _enf_prequential(s.X, s.y, random_state=1)
    b = _enf_prequential(s.X, s.y, random_state=2)
    return {
        "title": "self.rng is created but never used (the model is deterministic)",
        "numbers": {"occurrences_of_self_rng": uses,
                    "predictions_differ_between_random_states": int(np.sum(a != b))},
        "holds": uses == 1 and np.array_equal(a, b),
    }


def check_majority_class(n: int = 5000) -> dict:
    """kappa over the last 1000 of n samples, test-then-train, warm-up scaling."""
    streams = {
        "sea_v0": make_stream("sea_none", TUNING_SEED, n, "warmup", {"variant_a": 0}),
        "agrawal_f0": make_stream("agrawal_abrupt", TUNING_SEED, 2 * n, "warmup"),
        "blobs": make_stream("blobs_none", TUNING_SEED, n, "warmup"),
    }
    numbers = {}
    for name, s in streams.items():
        X, y = s.X[:n], s.y[:n]           # agrawal_abrupt: the first half is concept 0 only
        enf = _enf_prequential(X, y)
        ht, preds = tree.HoeffdingTreeClassifier(), np.empty(n, dtype=int)
        for t in range(n):
            x = dict(enumerate(X[t]))
            preds[t] = int(ht.predict_one(x) or 0)
            ht.learn_one(x, int(y[t]))
        numbers[name] = {"kappa_enf": round(_kappa(y[-1000:], enf[-1000:]), 3),
                         "kappa_enf_20_rules": round(
                             _kappa(y[-1000:], _enf_prequential(X, y, max_rules=20)[-1000:]), 3),
                         "kappa_hoeffding_tree": round(_kappa(y[-1000:], preds[-1000:]), 3),
                         "enf_share_majority_prediction":
                             round(float(np.mean(enf[-1000:] == np.bincount(y).argmax())), 3)}
    holds = all(numbers[k]["kappa_enf"] < 0.1 and numbers[k]["kappa_hoeffding_tree"] > 0.5
                for k in ("sea_v0", "agrawal_f0"))
    return {"title": "The model predicts only the majority class on SEA and Agrawal",
            "numbers": numbers, "holds": holds}


CHECKS = {
    "agrawal_same_concept": check_agrawal_same_concept,
    "rbf_default_no_drift": check_rbf_default_no_drift,
    "conceptdriftstream_overflow": check_conceptdriftstream_overflow,
    "swallowed_kwargs": check_swallowed_kwargs,
    "global_scaling_leak": check_global_scaling_leak,
    "rng_unused": check_rng_unused,
    "majority_class": check_majority_class,
}


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items()) + "}"
    return str(value)


def to_markdown(results: dict[str, dict]) -> str:
    lines = ["# Upstream checks (generated by src/utils/upstream_checks.py)", "",
             "| # | Check | Confirmed | Evidence |", "|---|-------|-----------|----------|"]
    for i, (key, r) in enumerate(results.items(), start=1):
        evidence = "; ".join(f"{k} = {_fmt(v)}" for k, v in r["numbers"].items())
        lines.append(f"| {i} | {r['title']} (`{key}`) | {'yes' if r['holds'] else 'NO'} | {evidence} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce the upstream issues (supplementary material).")
    parser.add_argument("--out", default=None, help="also write the Markdown table to this file")
    parser.add_argument("--only", default=None, help=f"comma-separated subset of {list(CHECKS)}")
    args = parser.parse_args(argv)
    names = list(CHECKS) if args.only is None else [s.strip() for s in args.only.split(",")]
    unknown = sorted(set(names) - set(CHECKS))
    if unknown:
        parser.error(f"unknown check(s) {unknown}; expected some of {list(CHECKS)}")

    results = {}
    for name in names:
        print(f"running {name} ...", flush=True)
        results[name] = CHECKS[name]()
    text = to_markdown(results)
    print(text)
    if args.out is not None:
        out = Path(args.out)
        if not out.is_absolute():
            out = REPO_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"written to {out}")
    # Non-zero exit if an issue could not be reproduced: the paper must not claim it then.
    return 0 if all(r["holds"] for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
