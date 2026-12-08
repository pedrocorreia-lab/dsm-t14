"""Prequential (test-then-train) runner and result writer (WS-B).

``run_prequential`` is the only place where a model meets the data. At every step t it does,
in this exact order (CLAUDE.md section 3, rule 2; src/contracts.py):

    1. y_hat = model.predict_one(x_t)      the model has not seen (x_t, y_t) yet
    2. error = int(y_hat != y_t)           the prediction and the error are recorded
    3. model.learn_one(x_t, y_t)           only now the label is shown to the model
    4. fired = trigger.update(error, t)    the detector sees the error of step t
    5. if fired: model.on_drift(t)         structural response

``run_one`` runs one experiment (stream, seed, variant, trigger) and writes the folder
``<out_root>/<run_id>/`` in the layout of CLAUDE.md section 4. A finished run is never
rewritten unless ``force`` is set.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
import tracemalloc
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.contracts import EVENT_COLUMNS, EVENT_TYPES, VARIANTS, StreamData
from src.utils.streams import make_stream
from src.utils.triggers import make_trigger

REPO_ROOT = Path(__file__).resolve().parents[2]

PER_SAMPLE_COLUMNS = ["t", "y", "y_hat", "correct", "n_rules", "alarm"]
SUMMARY_KEYS = [
    "n", "final_acc", "n_alarms", "alarm_ts", "drift_points", "drift_type",
    "runtime_s", "us_per_sample", "peak_mem_kb",
]
INDEX_COLUMNS = ["run_id", "stream", "seed", "variant", "trigger", "path"]
RUN_FILES = ["config.json", "per_sample.csv", "events.csv", "summary.json"]


def make_run_id(stream: str, seed: int, variant: str, trigger: str) -> str:
    return f"{stream}__s{seed}__{variant}__{trigger}"


# --------------------------------------------------------------------------------------
# The prequential loop
# --------------------------------------------------------------------------------------
def run_prequential(model, stream: StreamData, trigger) -> dict:
    """Walk through the stream once, test-then-train, and return what happened.

    Returns a dict with integer arrays of length n:
      y_hat    prediction made at step t (before the model saw y_t)
      n_rules  number of rules at the END of step t (after learn_one and on_drift)
      alarm    1 if the trigger fired at step t, else 0
    and ``runtime_s``, the wall-clock time of the loop only (stream generation, model
    construction and file writing are not included).
    """
    n = len(stream.y)
    # Read-only views: if a model ever tried to modify the data in place, numpy raises.
    X = stream.X.view()
    X.flags.writeable = False
    y = stream.y

    y_hat = np.empty(n, dtype=np.int64)
    n_rules = np.empty(n, dtype=np.int64)
    alarm = np.zeros(n, dtype=np.int64)

    start = time.perf_counter()
    for t in range(n):
        x_t = X[t]
        pred = int(model.predict_one(x_t))   # 1. TEST: label y[t] not used yet
        y_t = int(y[t])
        error = int(pred != y_t)             # 2. record prediction and error
        y_hat[t] = pred
        model.learn_one(x_t, y_t)            # 3. TRAIN
        if trigger.update(error, t):         # 4. detector sees the error of this step
            alarm[t] = 1
            model.on_drift(t)                # 5. structural response
        n_rules[t] = model.n_rules_
    runtime_s = time.perf_counter() - start

    return {"y_hat": y_hat, "n_rules": n_rules, "alarm": alarm, "runtime_s": runtime_s}


# --------------------------------------------------------------------------------------
# Provenance (what code and which packages produced a run)
# --------------------------------------------------------------------------------------
# Folders whose NEW (untracked) files also make a run "dirty": code that ran but is in no
# commit. Untracked files elsewhere (notes, drafts at the repo root) do not count.
CODE_DIRS = ["src", "experiments"]


def collect_provenance(repo_root: Path = REPO_ROOT) -> dict:
    """Git commit and package versions, stored in every config.json."""

    def git(*args: str) -> str:
        out = subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
        )
        if out.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
        return out.stdout.strip()

    import river  # imported here only to read the version

    return {
        "git_commit": git("rev-parse", "HEAD"),
        # True when tracked files were modified but not committed, or when there are new,
        # never-committed files in src/ or experiments/ (e.g. a new module that the run
        # imports): in both cases the commit hash alone does not describe the code that ran.
        "git_dirty": bool(
            git("status", "--porcelain", "--untracked-files=no")
            or git("status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS)
        ),
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "river": river.__version__,
            "platform": platform.platform(),
        },
    }


# --------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------
def _default_model_factory(variant: str, n_features: int, n_classes: int, params: dict):
    # Imported lazily so that this module can be tested with a dummy model only.
    from src.proposed.factory import make_model

    return make_model(variant, n_features, n_classes, params)


def _random_firings(spec: dict, out_root: Path) -> int:
    """How many times the random trigger must fire: the number of ADWIN alarms of the
    R0 run (detector only, model unchanged) on the same stream and seed."""
    ref_id = make_run_id(spec["stream"], spec["seed"], "R0", "adwin")
    ref = out_root / ref_id / "summary.json"
    if not ref.is_file():
        raise FileNotFoundError(
            f"The random trigger needs the finished run {ref_id!r} (missing {ref}). "
            "Run R0 with the adwin trigger on this stream and seed first."
        )
    return int(json.loads(ref.read_text(encoding="utf-8"))["n_alarms"])


def _build_trigger(spec: dict, stream: StreamData, out_root: Path):
    """Returns (trigger factory, extra info for config.json)."""
    name = spec["trigger"]
    kwargs: dict = {}
    if name == "oracle":
        # n lets the oracle fail loudly if drift point + delay falls past the end.
        kwargs.update(drift_points=stream.drift_points, n=len(stream.y))
    if name == "random":
        kwargs.update(
            n=len(stream.y), n_firings=_random_firings(spec, out_root), seed=spec["random_seed"]
        )
    # Recorded in config.json: only what the random trigger actually used (n, n_firings, seed).
    info = kwargs if name == "random" else {}
    return (lambda: make_trigger(name, spec["trigger_params"], **kwargs)), info


def _check_events(events: list[dict], run_id: str) -> None:
    for i, ev in enumerate(events):
        if set(ev) != set(EVENT_COLUMNS):
            raise ValueError(f"{run_id}: event {i} has keys {sorted(ev)}, expected {EVENT_COLUMNS}")
        if ev["event"] not in EVENT_TYPES:
            raise ValueError(f"{run_id}: event {i} has unknown type {ev['event']!r}")


# Settings that must match for an existing run folder to count as "this run, already done".
SAME_RUN_KEYS = [
    "stream", "seed", "n", "scaling", "variant", "trigger",
    "stream_params", "model_params", "trigger_params",
]


def _check_same_settings(run_dir: Path, spec: dict, run_id: str) -> None:
    """Fail loudly if an existing run folder was produced with different settings."""
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"{run_dir} exists but has no config.json; inspect it by hand")
    old = json.loads(config_path.read_text(encoding="utf-8"))
    different = [k for k in SAME_RUN_KEYS if old.get(k) != spec[k]]
    if different:
        details = "; ".join(f"{k}: existing={old.get(k)!r}, now={spec[k]!r}" for k in different)
        raise ValueError(
            f"{run_id} already exists in {run_dir.parent} with different settings ({details}). "
            "Use another output folder (--out) for this config, or --force to replace it."
        )


def run_one(spec: dict, model_factory: Callable | None = None) -> dict:
    """Run one experiment and write its folder. Returns {"run_id", "status", "path", ...}.

    spec keys: stream, seed, n, scaling, variant, trigger, stream_params, model_params,
               trigger_params, measure_memory, random_seed, out_root, force, provenance,
               config_name.
    status: "done" (written now) or "skipped" (the folder already existed and force is off).
    """
    required = [
        "stream", "seed", "n", "scaling", "variant", "trigger", "stream_params", "model_params",
        "trigger_params", "measure_memory", "random_seed", "out_root", "force", "provenance",
        "config_name",
    ]
    missing = [k for k in required if k not in spec]
    if missing:
        raise KeyError(f"run spec is missing {missing}")
    if spec["variant"] not in VARIANTS:
        raise ValueError(f"Unknown variant {spec['variant']!r}; expected one of {VARIANTS}")
    model_factory = model_factory or _default_model_factory

    out_root = Path(spec["out_root"])
    run_id = make_run_id(spec["stream"], spec["seed"], spec["variant"], spec["trigger"])
    run_dir = out_root / run_id
    if run_dir.exists():
        if not spec["force"]:
            # Results are never overwritten (CLAUDE.md section 3, rule 6). But only skip
            # if the existing run was made with the same settings: the run_id does not
            # contain n or the parameters, so e.g. the smoke run (n=1000) and the MVE run
            # (n=10000) of the same stream/seed/variant/trigger share one run_id.
            _check_same_settings(run_dir, spec, run_id)
            return {"run_id": run_id, "status": "skipped", "path": str(run_dir)}
        # With --force the old folder is NOT deleted here: it is replaced only at the very
        # end, once the new run is complete, so a crash never loses the old result.

    stream = make_stream(
        spec["stream"], spec["seed"], spec["n"], spec["scaling"], spec["stream_params"]
    )
    n, n_features = stream.X.shape
    new_trigger, trigger_info = _build_trigger(spec, stream, out_root)

    def new_model():
        return model_factory(spec["variant"], n_features, stream.n_classes, spec["model_params"])

    # ---- pass 1: the timed run. Nothing else is measured here, so the time is clean.
    model = new_model()
    res = run_prequential(model, stream, new_trigger())

    # ---- pass 2 (optional): the same run again under tracemalloc, to get peak memory.
    # It is a separate pass because tracemalloc makes Python several times slower, which
    # would spoil us_per_sample. Model and trigger are rebuilt from scratch.
    peak_mem_kb = None
    if spec["measure_memory"]:
        tracemalloc.start()
        try:
            res_mem = run_prequential(new_model(), stream, new_trigger())
            peak_mem_kb = tracemalloc.get_traced_memory()[1] / 1024.0
        finally:
            tracemalloc.stop()
        # Model and triggers are deterministic, so both passes must agree exactly.
        if not np.array_equal(res["y_hat"], res_mem["y_hat"]):
            raise RuntimeError(f"{run_id}: timed pass and memory pass gave different predictions")

    events = list(model.events)
    _check_events(events, run_id)

    correct = (res["y_hat"] == stream.y).astype(np.int64)
    alarm_ts = [int(t) for t in np.flatnonzero(res["alarm"])]
    per_sample = pd.DataFrame(
        {
            "t": np.arange(n, dtype=np.int64),
            "y": stream.y.astype(np.int64),
            "y_hat": res["y_hat"],
            "correct": correct,
            "n_rules": res["n_rules"],
            "alarm": res["alarm"],
        },
        columns=PER_SAMPLE_COLUMNS,
    )
    summary = {
        "n": int(n),
        "final_acc": float(correct.mean()),
        "n_alarms": len(alarm_ts),
        "alarm_ts": alarm_ts,
        "drift_points": list(stream.drift_points),
        "drift_type": stream.drift_type,
        "runtime_s": float(res["runtime_s"]),
        "us_per_sample": float(res["runtime_s"] / n * 1e6),
        "peak_mem_kb": peak_mem_kb,  # null when measure_memory is false
    }
    config = {
        "run_id": run_id,
        "config_name": spec["config_name"],
        "stream": spec["stream"],
        "seed": int(spec["seed"]),
        "n": int(n),
        "n_features": int(n_features),
        "n_classes": int(stream.n_classes),
        "scaling": spec["scaling"],
        "variant": spec["variant"],
        "trigger": spec["trigger"],
        "stream_params": spec["stream_params"],
        "model_params": spec["model_params"],
        "trigger_params": spec["trigger_params"],
        "trigger_info": trigger_info,  # for "random": n, n_firings and the seed actually used
        "measure_memory": bool(spec["measure_memory"]),
        **spec["provenance"],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    # Write into a temporary folder and rename it at the very end. So a folder named
    # <run_id> exists only for complete runs, and a crash can never leave half a result
    # that a later call would skip as "already done".
    tmp_dir = out_root / f"{run_id}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)  # leftover of a crashed attempt, never a finished run
    tmp_dir.mkdir(parents=True)
    (tmp_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    per_sample.to_csv(tmp_dir / "per_sample.csv", index=False)
    pd.DataFrame(events, columns=EVENT_COLUMNS).to_csv(tmp_dir / "events.csv", index=False)
    (tmp_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if run_dir.exists():
        # Only reached with force. The new run is complete in tmp_dir, so only now is the
        # old one moved aside, the new one put in place, and the old one deleted.
        old_dir = out_root / f"{run_id}.old"
        if old_dir.exists():
            shutil.rmtree(old_dir)  # leftover of a crash during an earlier replacement
        run_dir.rename(old_dir)
        tmp_dir.rename(run_dir)
        shutil.rmtree(old_dir)
    else:
        tmp_dir.rename(run_dir)

    return {
        "run_id": run_id,
        "status": "done",
        "path": str(run_dir),
        "final_acc": summary["final_acc"],
        "n_alarms": summary["n_alarms"],
        "runtime_s": summary["runtime_s"],
    }


def run_one_safe(spec: dict) -> dict:
    """``run_one`` for worker processes: an exception becomes a "failed" result with the
    full traceback, so the main process can report every failure and exit with an error."""
    try:
        return run_one(spec)
    except Exception as exc:  # noqa: BLE001 - reported loudly by the caller
        run_id = make_run_id(spec["stream"], spec["seed"], spec["variant"], spec["trigger"])
        return {
            "run_id": run_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


# --------------------------------------------------------------------------------------
# runs_index.csv
# --------------------------------------------------------------------------------------
def update_index(index_path: Path, out_root: Path, specs: list[dict]) -> int:
    """Add the finished runs among ``specs`` to runs_index.csv (one row per finished run).

    Existing rows are kept. Only called from the main process, so there are no concurrent
    writes. Returns the number of rows in the index.
    """
    rows: dict[str, dict] = {}
    if index_path.is_file():
        old = pd.read_csv(index_path, dtype=str)
        if list(old.columns) != INDEX_COLUMNS:
            raise ValueError(f"{index_path} has columns {list(old.columns)}, expected {INDEX_COLUMNS}")
        rows = {r["run_id"]: r for r in old.to_dict("records")}
    for spec in specs:
        run_id = make_run_id(spec["stream"], spec["seed"], spec["variant"], spec["trigger"])
        run_dir = Path(out_root) / run_id
        if not all((run_dir / f).is_file() for f in RUN_FILES):
            continue  # not finished (failed or not run yet)
        try:
            shown = run_dir.resolve().relative_to(REPO_ROOT).as_posix()  # relative to the repo
        except ValueError:
            shown = run_dir.as_posix()  # output folder outside the repo (e.g. in tests)
        rows[run_id] = {
            "run_id": run_id, "stream": spec["stream"], "seed": str(spec["seed"]),
            "variant": spec["variant"], "trigger": spec["trigger"], "path": shown,
        }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([rows[k] for k in sorted(rows)], columns=INDEX_COLUMNS)
    table.to_csv(index_path, index=False)
    return len(table)
