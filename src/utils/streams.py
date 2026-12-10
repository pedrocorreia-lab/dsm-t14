"""Data streams with known drift points and REAL concept change (WS-B).

Entry point: ``make_stream(name, seed, n, scaling) -> StreamData``.

Why we do not reuse the upstream "drift" streams
------------------------------------------------
The upstream script builds its drift streams so that nothing actually changes (see
paper/supplementary/): Agrawal(seed=1) -> Agrawal(seed=2) keeps the same classification function, and
RandomRBFDrift() keeps the default change_speed=0.0. Here the concept change is explicit.

How the synthetic drift streams are built ("lockstep relabelling")
------------------------------------------------------------------
For SEA and Agrawal, river generates the features from the seed only; the ``variant`` /
``classification_function`` argument only decides how a feature vector is LABELLED. So two
generators with the same seed and different concepts produce exactly the same x_t at every
step t, with different labels (this is asserted at run time, sample by sample).

We advance both generators together and, at each step, keep the label of concept A or of
concept B. The result:

* the feature sequence X is identical to the no-drift stream with the same seed, so the
  input distribution P(x) does not change;
* only P(y | x) changes, at the positions we choose. This is "real" concept drift in the
  sense of Gama et al. (2014), "A survey on concept drift adaptation", ACM Computing Surveys.

We do not use ``river.datasets.synth.ConceptDriftStream`` because in river 0.26.1 it raises
``OverflowError: math range error`` for an abrupt drift (``width=1``) at any realistic
position (it evaluates ``math.exp(-4 * (t - position) / width)`` without clipping). For the
gradual stream we use the same sigmoid as that class, with the exponent clipped.

Index convention: ``drift_points`` are 0-based row indices. For an abrupt drift at d, row d
is the first row labelled by the new concept. For a gradual drift, d is the centre of the
transition (the row where the new concept is used with probability 0.5).
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterable

import numpy as np
from river.datasets import Elec2, synth

from src.contracts import DRIFT_TYPES, StreamData

SCALINGS = ["global", "warmup"]

# Parameters shared by every stream.
#   warmup_n: number of initial rows used to fit the min-max scaler when scaling="warmup".
COMMON_DEFAULTS = {"warmup_n": 500}

# Shared defaults of the Gaussian-cluster streams (see gaussian_concepts()). n_clusters=2 since
# 2026-12-01: it is the only setting the baseline learns with max_rules=5 (docs/DECISIONS.md);
# with 2 groups the drift swaps the two classes. 4 groups can still be requested via params.
_GAUSSIAN_DEFAULTS = {
    "n_clusters": 2, "n_features": 2, "cluster_std": 0.08, "min_separation": 0.3,
    "flip_fraction": 0.5,
}

# Default construction parameters of each stream. They can be overridden from the experiment
# config through ``make_stream(..., params={...})``; unknown keys are rejected.
# The SEA pair 0 -> 2 is the one fixed in the task plan (it changes about 7.5% of the labels;
# the pair 2 -> 3 changes about 21%). Which pair to use is a group decision for M6.
STREAM_DEFAULTS: dict[str, dict] = {
    "sea_abrupt": {"variant_a": 0, "variant_b": 2, "noise": 0.0},
    "sea_recurring": {"variant_a": 0, "variant_b": 2, "noise": 0.0},
    "sea_none": {"variant_a": 0, "noise": 0.0},
    "agrawal_abrupt": {"function_a": 0, "function_b": 2},
    "agrawal_gradual": {"function_a": 0, "function_b": 2, "width": 1000},
    "rbf_incremental": {
        "change_speed": 0.0001,
        "n_features": 10,
        "n_centroids": 50,
        "n_drift_centroids": 50,
    },
    # drop_date: remove the first feature, ``date``. It is a time stamp that grows from 0 to 1
    # over the whole file, so with scaling="warmup" (fitted on ~10 days) it reaches values near
    # 2000 and dominates every distance in the model. Default False keeps the stream as in the
    # upstream script; the decision to drop it is recorded in docs/DECISIONS.md (2026-12-01).
    "elec2": {"drop_date": False},
    # Gaussian-cluster streams (added 2026-12-01, Phase 2). The baseline cannot learn SEA or
    # Agrawal (kappa ~ 0 before the drift, see docs/DECISIONS.md), but it does learn data made
    # of well-separated groups. See gaussian_concepts() for the construction.
    "gaussian_abrupt": dict(_GAUSSIAN_DEFAULTS),
    "gaussian_gradual": {**_GAUSSIAN_DEFAULTS, "width": 1000},
    "gaussian_recurring": dict(_GAUSSIAN_DEFAULTS),
    # Gaussian groups that MOVE at the drift (added 2026-12-01, Phase 2): P(x) and P(y|x) change,
    # and the old rules cannot separate the new groups. See gaussian_shift_concepts().
    "gaussian_shift_abrupt": {"cluster_std": 0.08},
    "gaussian_shift_gradual": {"cluster_std": 0.08, "width": 1000},
    "gaussian_shift_recurring": {"cluster_std": 0.08},
}

STREAM_NAMES = list(STREAM_DEFAULTS)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _resolve_params(name: str, params: dict | None) -> dict:
    """Merge user parameters over the defaults; fail loudly on a key we do not know."""
    allowed = {**COMMON_DEFAULTS, **STREAM_DEFAULTS[name]}
    params = dict(params or {})
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise ValueError(
            f"Unknown parameter(s) {unknown} for stream {name!r}; allowed: {sorted(allowed)}"
        )
    return {**allowed, **params}


def _row(x: dict, keys: list) -> list[float]:
    """One river sample (a dict) as a list of floats, in a fixed feature order."""
    if list(x) != keys:
        raise ValueError(f"Feature names changed inside the stream: {list(x)} != {keys}")
    return [float(x[k]) for k in keys]


def _take(dataset: Iterable, n: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    """First n samples of a river dataset as arrays (X float, y int)."""
    X, y, keys = [], [], None
    for x, label in itertools.islice(iter(dataset), n):
        if keys is None:
            keys = list(x)  # feature order of the first sample, kept for the whole stream
        X.append(_row(x, keys))
        y.append(int(label))  # booleans (SEA, Elec2) become 0/1, like in the upstream script
    if len(y) != n:
        raise ValueError(f"{what}: asked for {n} samples but the source only has {len(y)}")
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def _relabel(
    make_concept: Callable[[object], Iterable],
    concept_a,
    concept_b,
    use_b: np.ndarray,
    what: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Lockstep relabelling (see the module docstring).

    make_concept(c) builds the river generator for concept c (same seed for both concepts).
    use_b[t] is True when row t must carry the label of concept B, False for concept A.
    """
    if concept_a == concept_b:
        # This is exactly the mistake of the upstream script: a "drift" between equal concepts.
        raise ValueError(f"{what}: concept A and concept B are identical ({concept_a!r}); no drift")
    n = len(use_b)
    X, y, keys = [], [], None
    gen_a, gen_b = iter(make_concept(concept_a)), iter(make_concept(concept_b))
    for t, ((xa, ya), (xb, yb)) in enumerate(itertools.islice(zip(gen_a, gen_b), n)):
        if xa != xb:
            # Our construction relies on both concepts seeing the same x_t. If a river update
            # ever breaks this, we must notice instead of silently building something else.
            raise RuntimeError(f"{what}: the two concepts produced different features at t={t}")
        if keys is None:
            keys = list(xa)
        X.append(_row(xa, keys))
        y.append(int(yb) if use_b[t] else int(ya))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def _scale(X: np.ndarray, scaling: str, warmup_n: int) -> np.ndarray:
    """Min-max scaling, with the minimum and maximum taken from one of two places.

    "global": from the whole stream, as the upstream script does. It uses future data
              (the min/max of samples not seen yet), so it is kept only to be baseline-faithful.
    "warmup": from the first ``warmup_n`` rows only. Later values may fall outside [0, 1];
              they are NOT clipped, so that no information about the future is used.
    The choice between the two was decided on 2026-12-01 (docs/DECISIONS.md).
    """
    if scaling == "global":
        ref = X
    elif scaling == "warmup":
        if not 0 < warmup_n <= len(X):
            raise ValueError(f"warmup_n={warmup_n} must be in 1..n (n={len(X)})")
        ref = X[:warmup_n]
    else:
        raise ValueError(f"Unknown scaling {scaling!r}; expected one of {SCALINGS}")
    lo, hi = ref.min(axis=0), ref.max(axis=0)
    span = hi - lo
    # A feature that is constant in the reference rows would give 0/0; map it to 0 instead.
    span = np.where(span > 0, span, 1.0)
    return (X - lo) / span


def gradual_probability(n: int, position: int, width: int) -> np.ndarray:
    """P(row t is labelled by the new concept) for a gradual drift centred at ``position``.

    Same sigmoid as river's ConceptDriftStream, 1 / (1 + exp(-4 (t - position) / width)),
    but with the exponent clipped so that it cannot overflow.
    """
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    t = np.arange(n, dtype=float)
    v = np.clip(-4.0 * (t - position) / float(width), -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(v))


# --------------------------------------------------------------------------------------
# Stream builders: each returns (X_raw, y, n_classes, drift_points, drift_type)
# --------------------------------------------------------------------------------------
def _sea(seed: int, noise: float):
    return lambda variant: synth.SEA(variant=variant, noise=noise, seed=seed)


def _agrawal(seed: int):
    return lambda fn: synth.Agrawal(classification_function=fn, seed=seed)


def _build_sea_abrupt(seed, n, p):
    d = n // 2
    use_b = np.arange(n) >= d  # rows d..n-1 are labelled by the new concept
    X, y = _relabel(_sea(seed, p["noise"]), p["variant_a"], p["variant_b"], use_b, "sea_abrupt")
    return X, y, 2, [d], "abrupt"


def _build_sea_recurring(seed, n, p):
    d1, d2 = n // 3, 2 * n // 3
    t = np.arange(n)
    use_b = (t >= d1) & (t < d2)  # A, then B, then back to A
    X, y = _relabel(_sea(seed, p["noise"]), p["variant_a"], p["variant_b"], use_b, "sea_recurring")
    return X, y, 2, [d1, d2], "recurring"


def _build_sea_none(seed, n, p):
    X, y = _take(synth.SEA(variant=p["variant_a"], noise=p["noise"], seed=seed), n, "sea_none")
    return X, y, 2, [], "none"


def _build_agrawal_abrupt(seed, n, p):
    d = n // 2
    use_b = np.arange(n) >= d
    X, y = _relabel(_agrawal(seed), p["function_a"], p["function_b"], use_b, "agrawal_abrupt")
    return X, y, 2, [d], "abrupt"


def _build_agrawal_gradual(seed, n, p):
    d = n // 2
    # Around d, each row is labelled by the new concept with a probability that grows from
    # 0 to 1 over roughly ``width`` rows. The coin flips use their own seeded generator.
    rng = np.random.default_rng(seed)
    use_b = rng.random(n) < gradual_probability(n, d, int(p["width"]))
    X, y = _relabel(_agrawal(seed), p["function_a"], p["function_b"], use_b, "agrawal_gradual")
    return X, y, 2, [d], "gradual"


def _build_rbf_incremental(seed, n, p):
    if not p["change_speed"] > 0:
        # change_speed=0 (river's default) means the centroids never move: no drift at all.
        raise ValueError(f"rbf_incremental needs change_speed > 0, got {p['change_speed']}")
    gen = synth.RandomRBFDrift(
        seed_model=seed,
        seed_sample=seed,
        n_classes=2,
        n_features=int(p["n_features"]),
        n_centroids=int(p["n_centroids"]),
        change_speed=float(p["change_speed"]),
        n_drift_centroids=int(p["n_drift_centroids"]),
    )
    X, y = _take(gen, n, "rbf_incremental")
    # The centroids move a little at every step, so there is no single drift point.
    return X, y, 2, [], "incremental"


def gaussian_concepts(
    seed: int, n: int, p: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Features and the labels of BOTH concepts for the Gaussian-cluster streams.

    Construction (all random choices come from generators seeded with ``seed``):
    * ``n_clusters`` centres drawn uniformly in [0.15, 0.85]^d, redrawn until every pair is at
      least ``min_separation`` apart (Euclidean), so the groups are clearly separated.
    * Each row picks a cluster uniformly at random and adds N(0, cluster_std^2) noise per
      feature. P(x) is the same for the whole stream.
    * Concept A: cluster c has class c % 2 (two classes, alternating, so classes are balanced).
    * Concept B: the class of ``flip_fraction`` of the clusters of EACH class is swapped (with
      4 clusters and 0.5: one class-0 and one class-1 cluster). Class balance is kept, so the
      majority class does not change and a majority-class predictor cannot hide the drift;
      about ``flip_fraction`` of the labels change. With 2 clusters (the default) the one
      cluster of each class flips, so every label is swapped.
    Returns X (n, d), y under concept A, y under concept B, and the cluster index of each row.
    """
    k, d = int(p["n_clusters"]), int(p["n_features"])
    if k < 2 or k % 2:
        raise ValueError(f"n_clusters must be even and >= 2, got {k}")
    if not 0 < p["flip_fraction"] <= 1:
        raise ValueError(f"flip_fraction must be in (0, 1], got {p['flip_fraction']}")
    rng_c = np.random.default_rng([seed, 0])   # centres
    for _ in range(10_000):
        C = rng_c.uniform(0.15, 0.85, size=(k, d))
        dist = np.sqrt(((C[:, None, :] - C[None, :, :]) ** 2).sum(-1))
        if dist[np.triu_indices(k, 1)].min() >= p["min_separation"]:
            break
    else:
        raise ValueError("could not place the cluster centres; lower min_separation")
    rng_x = np.random.default_rng([seed, 1])   # rows
    cluster = rng_x.integers(0, k, size=n)
    X = C[cluster] + rng_x.normal(0.0, float(p["cluster_std"]), size=(n, d))
    label_a = np.arange(k) % 2
    label_b = label_a.copy()
    rng_f = np.random.default_rng([seed, 2])   # which clusters flip
    n_flip = max(1, int(round(p["flip_fraction"] * k / 2)))
    for c in (0, 1):
        members = np.flatnonzero(label_a == c)
        label_b[rng_f.permutation(members)[:n_flip]] ^= 1
    return X, label_a[cluster], label_b[cluster], cluster


# Layouts of the gaussian_shift_* streams (raw feature space, before min-max scaling).
# Row c of each array is the centre of class c.
#   Concept A: class 0 at (0.25, 0.25), class 1 at (0.75, 0.75)  -> groups on one diagonal.
#   Concept B: class 0 at (0.25, 0.75), class 1 at (0.75, 0.25)  -> groups on the OTHER diagonal.
# Each B group is at the same distance (0.5 in both coordinates) from BOTH A groups: it lies on
# the bisector of the two old centres. A rule placed on an A group therefore gives the same
# activation to the two B groups, so no combination of the old rules' consequents can predict
# different classes for them (the old concept is at chance level, kappa ~ 0, on the new data).
# Recovering needs rules centred on the new groups, i.e. a structural change. Both layouts span
# the same range [0.25, 0.75] per feature, so warm-up scaling fitted on concept A keeps the new
# groups inside [0, 1] (apart from the Gaussian tails).
SHIFT_CENTRES_A = np.array([[0.25, 0.25], [0.75, 0.75]])
SHIFT_CENTRES_B = np.array([[0.25, 0.75], [0.75, 0.25]])


def gaussian_shift_concepts(
    seed: int, n: int, p: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of both layouts for the gaussian_shift_* streams.

    Each row t has one class y_t (uniform, balanced) and one noise vector; X_a[t] places it in
    layout A and X_b[t] in layout B (SHIFT_CENTRES_*). The stream keeps, row by row, either the
    A or the B version. Returns X_a, X_b, y.
    """
    rng = np.random.default_rng([seed, 10])
    y = rng.integers(0, 2, size=n)
    noise = rng.normal(0.0, float(p["cluster_std"]), size=(n, 2))
    return SHIFT_CENTRES_A[y] + noise, SHIFT_CENTRES_B[y] + noise, y


def _shift_rows(seed, n, p, use_b):
    X_a, X_b, y = gaussian_shift_concepts(seed, n, p)
    return np.where(use_b[:, None], X_b, X_a), y


def _build_gaussian_shift_abrupt(seed, n, p):
    d = n // 2
    X, y = _shift_rows(seed, n, p, np.arange(n) >= d)
    return X, y, 2, [d], "abrupt"


def _build_gaussian_shift_gradual(seed, n, p):
    d = n // 2
    rng = np.random.default_rng([seed, 11])    # coin flips of the transition
    X, y = _shift_rows(seed, n, p, rng.random(n) < gradual_probability(n, d, int(p["width"])))
    return X, y, 2, [d], "gradual"


def _build_gaussian_shift_recurring(seed, n, p):
    d1, d2 = n // 3, 2 * n // 3
    t = np.arange(n)
    X, y = _shift_rows(seed, n, p, (t >= d1) & (t < d2))
    return X, y, 2, [d1, d2], "recurring"


def _build_gaussian_abrupt(seed, n, p):
    X, ya, yb, _ = gaussian_concepts(seed, n, p)
    d = n // 2
    return X, np.where(np.arange(n) >= d, yb, ya), 2, [d], "abrupt"


def _build_gaussian_gradual(seed, n, p):
    X, ya, yb, _ = gaussian_concepts(seed, n, p)
    d = n // 2
    rng = np.random.default_rng([seed, 3])     # coin flips of the transition
    use_b = rng.random(n) < gradual_probability(n, d, int(p["width"]))
    return X, np.where(use_b, yb, ya), 2, [d], "gradual"


def _build_gaussian_recurring(seed, n, p):
    X, ya, yb, _ = gaussian_concepts(seed, n, p)
    d1, d2 = n // 3, 2 * n // 3
    t = np.arange(n)
    return X, np.where((t >= d1) & (t < d2), yb, ya), 2, [d1, d2], "recurring"


def _build_elec2(seed, n, p):
    # Real data: the seed has no effect (it is only recorded), drift points are unknown.
    # river downloads the file (about 3 MB) the first time it is used.
    X, y = _take(Elec2(), n, "elec2")
    if p["drop_date"]:
        first = next(iter(Elec2()))[0]
        if list(first)[0] != "date":
            # The column we drop must really be the time stamp; fail if river reorders them.
            raise RuntimeError(f"elec2: expected 'date' as first feature, got {list(first)}")
        X = X[:, 1:]
    return X, y, 2, [], "unknown"


_BUILDERS = {
    "sea_abrupt": _build_sea_abrupt,
    "sea_recurring": _build_sea_recurring,
    "sea_none": _build_sea_none,
    "agrawal_abrupt": _build_agrawal_abrupt,
    "agrawal_gradual": _build_agrawal_gradual,
    "rbf_incremental": _build_rbf_incremental,
    "elec2": _build_elec2,
    "gaussian_abrupt": _build_gaussian_abrupt,
    "gaussian_gradual": _build_gaussian_gradual,
    "gaussian_recurring": _build_gaussian_recurring,
    "gaussian_shift_abrupt": _build_gaussian_shift_abrupt,
    "gaussian_shift_gradual": _build_gaussian_shift_gradual,
    "gaussian_shift_recurring": _build_gaussian_shift_recurring,
}


def make_stream(
    name: str, seed: int, n: int, scaling: str, params: dict | None = None
) -> StreamData:
    """Build one stream, fully in memory.

    name:    one of STREAM_NAMES.
    seed:    seed of the generator; the same (name, seed, n, scaling, params) always gives
             exactly the same arrays.
    n:       number of samples.
    scaling: "global" or "warmup" (see ``_scale``).
    params:  optional overrides of STREAM_DEFAULTS[name] / COMMON_DEFAULTS.
    """
    if name not in _BUILDERS:
        raise ValueError(f"Unknown stream {name!r}; expected one of {STREAM_NAMES}")
    if scaling not in SCALINGS:
        raise ValueError(f"Unknown scaling {scaling!r}; expected one of {SCALINGS}")
    if not isinstance(n, int) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    p = _resolve_params(name, params)

    X_raw, y, n_classes, drift_points, drift_type = _BUILDERS[name](int(seed), n, p)

    if drift_type not in DRIFT_TYPES:
        raise ValueError(f"Internal error: drift type {drift_type!r} is not in the contract")
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError(f"{name}: labels outside 0..{n_classes - 1}")

    return StreamData(
        name=name,
        X=_scale(X_raw, scaling, int(p["warmup_n"])),
        y=y,
        n_classes=n_classes,
        drift_points=[int(d) for d in drift_points],
        drift_type=drift_type,
        seed=int(seed),
    )
