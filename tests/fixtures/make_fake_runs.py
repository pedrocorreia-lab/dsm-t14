"""Fake experiment results with KNOWN answers, in the exact layout of CLAUDE.md section 4.

Why this exists
---------------
WS-C (metrics, statistics, figures) must be testable before the real model (WS-A) and the real
runner (WS-B) exist. This module writes ``<results_dir>/runs/<run_id>/`` folders that look exactly
like real runs, but whose accuracy curve and rule events are built by hand, so every metric has a
value we can work out on paper and assert in a test.

How the accuracy is made deterministic
--------------------------------------
Instead of drawing random errors, each accuracy level is a fixed repeating pattern of the sample
index t:

    level 0.9 : wrong only when t % 10 == 9     (9 correct out of every 10)
    level 0.8 : wrong only when t % 5  == 4     (4 correct out of every 5)
    level 0.5 : correct only when t is even     (1 correct out of every 2)

Any 500 consecutive samples of one level therefore contain exactly 450 / 400 / 250 correct
predictions, wherever the window starts. That is what makes the expected values exact.

Labels are y_t = t % 2 (two balanced classes); y_hat equals y when the prediction is "correct"
and the other class otherwise.

Usage
-----
    from tests.fixtures.make_fake_runs import make_fake_results
    make_fake_results(tmp_path)            # writes tmp_path/runs/... and tmp_path/runs_index.csv

    python -m tests.fixtures.make_fake_runs --out some/empty/folder     # to look at the files

It never writes into an existing run folder (CLAUDE.md rule 6): it raises FileExistsError.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.contracts import EVENT_COLUMNS

PER_SAMPLE_COLUMNS = ["t", "y", "y_hat", "correct", "n_rules", "alarm"]
INDEX_COLUMNS = ["run_id", "stream", "seed", "variant", "trigger", "path"]
VARIANTS = ["baseline", "R0", "R1", "R2", "R3", "R4"]
SEEDS = (1, 2, 3, 4, 5)

# Events that add / remove one rule (used to rebuild the n_rules column from the events).
_CREATE = {"create"}
_REMOVE = {"remove_cap", "merge", "prune", "reset_remove"}

# ----------------------------------------------------------------------------------------------
# Shape of the fake streams
# ----------------------------------------------------------------------------------------------
N_ABRUPT = 6000          # length of the abrupt-drift streams
DRIFT = 3000             # the concept changes at t = 3000 (first sample of the new concept)
ALARM_FALSE = 1000       # an alarm long before the drift: a false alarm
ALARM_TRUE = 3050        # an alarm 50 samples after the drift: the detection
N_NONE = 4000            # length of the no-drift stream
NONE_ALARMS = [100, 1000, 2500, 3800]   # all false; 100 and 3800 are too close to the edges

# How long the accuracy stays at 0.5 after the drift, for seed 1. Each later seed adds 20 samples.
# baseline and R0 are equal on purpose: R0 must reproduce the baseline exactly (WS-A requirement).
RECOVERY_LEN = {
    "sea_abrupt": {"baseline": 800, "R0": 800, "R1": 400, "R2": 600, "R3": 500, "R4": 700},
    "agrawal_abrupt": {"baseline": 900, "R0": 900, "R1": 500, "R2": 700, "R3": 600, "R4": 800},
}
SEED_STEP = 20

# Accuracy level in [1001, 1501) of the no-drift stream, i.e. right after the alarm at t=1000.
# 0.9 means "the response did no harm"; lower means the false alarm cost accuracy.
NONE_DIP_LEVEL = {"baseline": 0.9, "R0": 0.9, "R1": 0.9, "R2": 0.8, "R3": 0.9, "R4": 0.5}


# ----------------------------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------------------------
def level_pattern(level: float, t: np.ndarray) -> np.ndarray:
    """0/1 array: is the prediction at index t correct, for a given accuracy level."""
    if level == 0.9:
        return (t % 10 != 9).astype(int)
    if level == 0.8:
        return (t % 5 != 4).astype(int)
    if level == 0.5:
        return (t % 2 == 0).astype(int)
    raise ValueError(f"no deterministic pattern for accuracy level {level}")


def build_correct(n: int, segments: list[tuple[int, float]]) -> np.ndarray:
    """Piecewise-constant accuracy. ``segments`` = [(start_index, level), ...], sorted by start.

    Example: [(0, 0.9), (3000, 0.5), (3800, 0.9)] is 0.9, drops to 0.5 at t=3000 and is back
    at 0.9 from t=3800.
    """
    t = np.arange(n)
    correct = np.zeros(n, dtype=int)
    for i, (start, level) in enumerate(segments):
        end = segments[i + 1][0] if i + 1 < len(segments) else n
        correct[start:end] = level_pattern(level, t[start:end])
    return correct


def ev(t: int, event: str, rule_id: int = -1, rule_age: int = -1, rule_support: int = -1) -> dict:
    """One row of events.csv. -1 means "not about a single rule" (drift_response, recalibrate)."""
    return {"t": t, "event": event, "rule_id": rule_id, "rule_age": rule_age,
            "rule_support": rule_support}


def n_rules_from_events(n: int, events: list[dict]) -> np.ndarray:
    """Number of rules after each step, rebuilt from the create / removal events."""
    delta = np.zeros(n, dtype=int)
    for e in events:
        if e["event"] in _CREATE:
            delta[e["t"]] += 1
        elif e["event"] in _REMOVE:
            delta[e["t"]] -= 1
    return np.cumsum(delta)


def run_id_of(stream: str, seed: int, variant: str, trigger: str) -> str:
    return f"{stream}__s{seed}__{variant}__{trigger}"


def write_run(results_dir: Path, *, stream: str, seed: int, variant: str, trigger: str,
              correct: np.ndarray, n_rules: np.ndarray, alarm_ts: list[int], events: list[dict],
              drift_points: list[int], drift_type: str, us_per_sample: float = 50.0,
              peak_mem_kb: float | None = None) -> Path:
    """Write one run folder (config.json, per_sample.csv, events.csv, summary.json)."""
    results_dir = Path(results_dir)
    rid = run_id_of(stream, seed, variant, trigger)
    run_dir = results_dir / "runs" / rid
    if run_dir.exists():
        raise FileExistsError(f"run already exists, refusing to overwrite: {run_dir}")
    run_dir.mkdir(parents=True)

    n = len(correct)
    t = np.arange(n)
    y = t % 2
    y_hat = np.where(correct == 1, y, 1 - y)
    alarm = np.zeros(n, dtype=int)
    alarm[list(alarm_ts)] = 1

    with open(run_dir / "per_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PER_SAMPLE_COLUMNS)
        w.writerows(zip(t.tolist(), y.tolist(), y_hat.tolist(), correct.tolist(),
                        n_rules.tolist(), alarm.tolist()))

    # Header is always written, even when there are no events (contract).
    with open(run_dir / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EVENT_COLUMNS)
        w.writeheader()
        w.writerows(events)

    config = {
        "stream": stream, "seed": seed, "n": n, "variant": variant, "trigger": trigger,
        "params": {"max_rules": 5, "tau_merge": 0.62, "scaling": "global"},
        "git_commit": "fake", "versions": {"python": "3.11.5"},
        "timestamp": "2026-11-12T00:00:00",
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    summary = {
        "n": n, "final_acc": float(correct.mean()), "n_alarms": len(alarm_ts),
        "alarm_ts": list(alarm_ts), "drift_points": list(drift_points), "drift_type": drift_type,
        "runtime_s": us_per_sample * n / 1e6, "us_per_sample": us_per_sample,
        "peak_mem_kb": peak_mem_kb,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    index = results_dir / "runs_index.csv"
    new = not index.exists()
    with open(index, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(INDEX_COLUMNS)
        w.writerow([rid, stream, seed, variant, trigger, f"runs/{rid}"])
    return run_dir


# ----------------------------------------------------------------------------------------------
# Hand-made rule events
# ----------------------------------------------------------------------------------------------
def _initial_rules() -> list[dict]:
    """Every instrumented run starts by creating rules 0, 1, 2 at t = 0, 5, 20."""
    return [ev(0, "create", 0, 0, 1), ev(5, "create", 1, 0, 1), ev(20, "create", 2, 0, 1)]


def abrupt_events(variant: str) -> list[dict]:
    """Rule events of an abrupt-drift run. Alarms at ALARM_FALSE=1000 and ALARM_TRUE=3050.

    Common part: rules 0,1,2 created at the start; rule 3 created and immediately merged at
    t=2800 (this falls in the 500 samples BEFORE the alarm at 3050, the "control" window).
    After the alarm at 3050 each variant behaves differently:

    R0  rules 10 and 11 are created (t=3060, 3100) and removed by the cap in the same step.
        This is the H1 signature: the alarm is followed by no lasting structural change.
    R1  rule 10 created at 3060 and kept until the end (old rule 0 is removed instead);
        rule 11 created at 3100 and removed by the cap at 3400 (it lived 300 samples).
    R2  rule 1 pruned by the response at t=3050 itself; rule 10 created at 3200 and kept.
    R3  recalibration at 3050; rules 10, 11 created at 3070, 3090 and kept.
    R4  rules 0 and 2 removed by the partial reset at 3050; rules 10, 11 created at 3055, 3080.
    """
    if variant == "baseline":
        return []      # the original class is not instrumented: events.csv has only the header
    a = ALARM_TRUE
    events = _initial_rules() + [
        ev(ALARM_FALSE, "drift_response"),
        ev(2800, "create", 3, 0, 1), ev(2800, "merge", 3, 0, 1),
        ev(a, "drift_response"),
    ]
    if variant == "R0":
        events += [ev(3060, "create", 10, 0, 1), ev(3060, "remove_cap", 10, 0, 1),
                   ev(3100, "create", 11, 0, 1), ev(3100, "remove_cap", 11, 0, 1)]
    elif variant == "R1":
        events += [ev(3060, "create", 10, 0, 1), ev(3060, "remove_cap", 0, 3060, 900),
                   ev(3100, "create", 11, 0, 1), ev(3400, "remove_cap", 11, 300, 120)]
    elif variant == "R2":
        events += [ev(a, "prune", 1, 3045, 400), ev(3200, "create", 10, 0, 1)]
    elif variant == "R3":
        events += [ev(a, "recalibrate"),
                   ev(3070, "create", 10, 0, 1), ev(3090, "create", 11, 0, 1)]
    elif variant == "R4":
        events += [ev(a, "reset_remove", 0, 3050, 900), ev(a, "reset_remove", 2, 3030, 50),
                   ev(3055, "create", 10, 0, 1), ev(3080, "create", 11, 0, 1)]
    else:
        raise ValueError(f"unknown variant {variant}")
    return events


def _baseline_n_rules(n: int) -> np.ndarray:
    """n_rules of the baseline = n_rules of R0 (same model), although its events are not logged."""
    return n_rules_from_events(n, abrupt_events("R0"))


# ----------------------------------------------------------------------------------------------
# The fake result set
# ----------------------------------------------------------------------------------------------
def _trigger_of(variant: str) -> str:
    # The baseline has no detector attached; all other arms use ADWIN.
    return "none" if variant == "baseline" else "adwin"


def make_fake_results(results_dir: Path, seeds: tuple[int, ...] = SEEDS) -> list[Path]:
    """Write the whole fake result set under ``results_dir``; return the run folders.

    Grid (every variant x every seed):
      sea_abrupt, agrawal_abrupt : 0.9 -> 0.5 at t=3000, back to 0.9 after RECOVERY_LEN samples
      sea_none                   : 0.9 all along, false alarms at NONE_ALARMS
    Edge cases (R0, seed 1 only):
      edge_never     : 0.9 -> 0.5 at t=3000 and never recovers
      edge_early     : drift at t=200, before the first full window of 500 samples
      edge_recurring : drifts at 2000 and 4000; accuracy falls at 2000 and stays at 0.5
    """
    results_dir = Path(results_dir)
    out = []

    for stream, lens in RECOVERY_LEN.items():
        for seed in seeds:
            for variant in VARIANTS:
                rec = lens[variant] + SEED_STEP * (seed - 1)
                correct = build_correct(N_ABRUPT, [(0, 0.9), (DRIFT, 0.5), (DRIFT + rec, 0.9)])
                events = abrupt_events(variant)
                base = variant == "baseline"
                out.append(write_run(
                    results_dir, stream=stream, seed=seed, variant=variant,
                    trigger=_trigger_of(variant), correct=correct,
                    n_rules=_baseline_n_rules(N_ABRUPT) if base
                    else n_rules_from_events(N_ABRUPT, events),
                    alarm_ts=[] if base else [ALARM_FALSE, ALARM_TRUE], events=events,
                    drift_points=[DRIFT], drift_type="abrupt",
                    us_per_sample=40.0 if base else 50.0 + VARIANTS.index(variant),
                    # Memory is measured in a separate pass; seed 1 has it, the others do not.
                    peak_mem_kb=1000.0 + 10 * VARIANTS.index(variant) if seed == 1 else None,
                ))

    for seed in seeds:
        for variant in VARIANTS:
            base = variant == "baseline"
            correct = build_correct(
                N_NONE, [(0, 0.9), (1001, NONE_DIP_LEVEL[variant]), (1501, 0.9)])
            events = [] if base else _initial_rules() + [
                ev(a, "drift_response") for a in NONE_ALARMS]
            out.append(write_run(
                results_dir, stream="sea_none", seed=seed, variant=variant,
                trigger=_trigger_of(variant), correct=correct,
                n_rules=n_rules_from_events(N_NONE, _initial_rules()),
                alarm_ts=[] if base else NONE_ALARMS, events=events,
                drift_points=[], drift_type="none",
            ))

    def edge(stream, n, segments, drifts, alarms, dtype):
        events = _initial_rules() + [ev(a, "drift_response") for a in alarms]
        out.append(write_run(
            results_dir, stream=stream, seed=1, variant="R0", trigger="adwin",
            correct=build_correct(n, segments), n_rules=n_rules_from_events(n, events),
            alarm_ts=alarms, events=events, drift_points=drifts, drift_type=dtype))

    edge("edge_never", 6000, [(0, 0.9), (3000, 0.5)], [3000], [3050], "abrupt")
    edge("edge_early", 3000, [(0, 0.9), (200, 0.5), (1000, 0.9)], [200], [250], "abrupt")
    edge("edge_recurring", 6000, [(0, 0.9), (2000, 0.5)], [2000, 4000], [], "recurring")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write the fake result set (for inspection).")
    parser.add_argument("--out", required=True, type=Path,
                        help="folder to write into, e.g. a scratch folder (NOT results/)")
    args = parser.parse_args()
    paths = make_fake_results(args.out)
    print(f"wrote {len(paths)} fake runs under {args.out / 'runs'}")
