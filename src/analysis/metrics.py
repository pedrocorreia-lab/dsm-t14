"""Metrics computed from finished runs (WS-C). Reads results/runs/<run_id>/ (CLAUDE.md section 4).

Conventions used everywhere in this module
------------------------------------------
* t runs from 0 to n-1. A drift point d is the FIRST sample of the new concept.
* W is the window length (default 500). Windows are never shortened: when a window does not fit
  in the stream the value is NaN and the case is flagged, so averages are never silently biased.
* ``correct[t]`` is 1 when the prequential prediction at step t was right.

Definitions (all parameters can be changed by the caller)
---------------------------------------------------------
Windowed accuracy   acc_W(t) = mean of correct over [t-W+1, t].  NaN for t < W-1.
Windowed kappa      Cohen's kappa over the same window: (p_o - p_e) / (1 - p_e), where p_o is the
                    windowed accuracy and p_e = sum_c P(y=c) * P(y_hat=c) is the agreement expected
                    by chance. NaN when p_e = 1 (only one class in the window).
Pre-drift level     L_pre(d) = mean of correct over [d-W, d-1].  NaN if d < W ("too_early").
Drop                L_pre(d) - min of acc_W(t) for t in [d, d+H). The interval is cut at the next
                    drift or at the end of the stream ("truncated"). Not clipped at zero.
Recovery time       theta = 0.95 * L_pre, t_min = position of the minimum above.
                    - if acc_W(t_min) >= theta the accuracy never fell: recovery = 0 ("no_drop");
                    - else recovery = t_rec - d, with t_rec the first t >= t_min such that
                      acc_W(t) >= theta, searched up to the next drift / end of the stream;
                    - if there is no such t the value is CENSORED: we only know the recovery takes
                      longer than what we observed, and we report that observed length (end - d).
                    We search from the minimum (not from d) because at t = d the window still
                    holds only pre-drift samples, so acc_W(d) is trivially above theta.
                    The value includes the lag of the window itself (up to W samples); the lag is
                    the same for every variant, so comparisons between variants are fair.
Kappa version       MAIN metric since 1 Dec (DECISIONS.md, frozen before the final runs): the same
                    drop / recovery on windowed kappa, with L = kappa_W(d-1), threshold 0.9 * L,
                    and "not learned" (drop and recovery NaN, never 0) when L <= 0. Plus the
                    kappa over the 1000 samples before d ("learned before the drift") and over
                    [d, d+2000) ("post-drift kappa"). See kappa_drift_recovery.
Whole-stream        accuracy and kappa are computed from eval_start on: warmup_n (500) with
                    warm-up scaling, 0 with global scaling.
Created / removed   From events.csv. created = "create"; removed = "remove_cap", "merge", "prune",
                    "reset_remove" (each takes one rule out of the rule base).
Churn after alarm   For an alarm at step a: created + removed with t in (a, a+H_c], plus the
                    "prune" / "reset_remove" events at t = a itself (these can only come from the
                    response called at step a). Control value: the same count over [a-H_c, a).
                    Net change: n_rules[a+H_c] - n_rules[a-1].
Rule survival (H1)  For every rule created in (a, a+H_c] after an alarm: lifetime = step of its
                    first removal - step of its creation. A rule still alive at the end of the
                    stream is censored (lifetime = n - t_create). "Removed in the same step"
                    (lifetime 0) is the signature of H1: the cap deletes the rule just created.
Age at removal      The rule_age column of the removal events.
Alarms              Number of alarms = sum of the alarm column (checked against summary.json).
                    With known drift points: the first alarm in [d, d+T_det) is the detection of d
                    (delay = a - d), all other alarms are false. drift_type "none": all false.
                    "unknown" / "incremental": alarms are not classified (NaN).
False-alarm cost    delta(a) = mean correct over [a+1, a+W] - mean correct over [a-W+1, a].
                    Negative = accuracy got worse after the alarm. NaN if a window does not fit.
Random, never fired A "random" run fires as often as ADWIN did in the R0 run of the same stream
                    and seed. If that was 0 times, the random run never called on_drift and is
                    the R0 run again; it says nothing about "random vs detector". Such runs are
                    flagged (``random_never_fired``) and left out of the comparisons.

The "baseline" variant is not instrumented: its events.csv is empty BY CONTRACT, which does not
mean "no rule was ever created". All event-based metrics are therefore NaN for it (not 0).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import EVENT_COLUMNS, EVENT_TYPES

PER_SAMPLE_COLUMNS = ["t", "y", "y_hat", "correct", "n_rules", "alarm"]
SUMMARY_KEYS = ["n", "final_acc", "n_alarms", "alarm_ts", "drift_points", "drift_type",
                "runtime_s", "us_per_sample", "peak_mem_kb"]
CONFIG_KEYS = ["stream", "seed", "variant", "trigger"]

CREATE_EVENTS = ["create"]
REMOVAL_EVENTS = ["remove_cap", "merge", "prune", "reset_remove"]
# Removals that can only be produced by on_drift(a), i.e. after the alarm of step a.
RESPONSE_REMOVALS = ["prune", "reset_remove"]

# Defaults (TASKS.md gives W = 500; the others are recorded in docs/DECISIONS.md at M6).
W_DEFAULT = 500
H_DEFAULT = 2000
HC_DEFAULT = 500
RECOVERY_FRAC = 0.95
DETECT_HORIZON = 1000
SURVIVAL_THRESHOLDS = (100, 500)

# Frozen kappa-based recovery protocol (docs/DECISIONS.md, 2026-12-01).
KAPPA_RECOVERY_FRAC = 0.9   # recovered when kappa_W >= 0.9 * L (kappa is noisier than accuracy)
LEARN_LEN = 1000            # "learned before the drift" = kappa over the last 1000 samples
POST_LEN = 2000             # post-drift kappa over [d, d+2000)
STRUCT_LEN = 1000           # structural counts after the drift over [d, d+1000)
ALIVE_AFTER = 100           # share of the new rules still alive 100 samples after creation
# Default of src/utils/streams.py COMMON_DEFAULTS["warmup_n"] (WS-B). config.json stores only the
# stream parameters set in the YAML file, so when warmup_n is not there the default applied.
WARMUP_N_DEFAULT = 500
DEFAULT_MAX_RULES = 5       # protocol value (DECISIONS.md); used when model_params does not set it

_EPS = 1e-12   # tolerance for ">=" on floating-point accuracies


# ----------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------
@dataclass
class Run:
    """One finished run, loaded in memory."""

    run_id: str
    path: Path
    config: dict
    summary: dict
    per_sample: pd.DataFrame
    events: pd.DataFrame

    @property
    def stream(self) -> str: return self.config["stream"]
    @property
    def seed(self) -> int: return int(self.config["seed"])
    @property
    def variant(self) -> str: return self.config["variant"]
    @property
    def trigger(self) -> str: return self.config["trigger"]
    @property
    def n(self) -> int: return len(self.per_sample)
    @property
    def correct(self) -> np.ndarray: return self.per_sample["correct"].to_numpy()
    @property
    def n_rules(self) -> np.ndarray: return self.per_sample["n_rules"].to_numpy()
    @property
    def drift_points(self) -> list[int]: return [int(d) for d in self.summary["drift_points"]]
    @property
    def drift_type(self) -> str: return self.summary["drift_type"]
    @property
    def alarm_ts(self) -> list[int]:
        return np.flatnonzero(self.per_sample["alarm"].to_numpy() == 1).tolist()

    @property
    def y(self) -> np.ndarray: return self.per_sample["y"].to_numpy()
    @property
    def y_hat(self) -> np.ndarray: return self.per_sample["y_hat"].to_numpy()

    @property
    def scaling(self) -> str:
        if "scaling" not in self.config:
            raise KeyError(f"{self.path}/config.json: missing key 'scaling'")
        return self.config["scaling"]

    @property
    def eval_start(self) -> int:
        """First sample counted by the whole-stream metrics (accuracy, kappa). With warm-up
        scaling the first warmup_n rows are scaled with their own min/max, so they are left out
        (DECISIONS.md 2026-12-01); with global scaling every sample counts."""
        if self.scaling != "warmup":
            return 0
        return int((self.config.get("stream_params") or {}).get("warmup_n", WARMUP_N_DEFAULT))

    @property
    def max_rules(self) -> int:
        return int((self.config.get("model_params") or {}).get("max_rules", DEFAULT_MAX_RULES))

    @property
    def events_available(self) -> bool:
        """False for the baseline, whose rule events are not logged (see module docstring)."""
        return self.variant != "baseline"


def load_run(run_dir: Path) -> Run:
    """Load one run folder and check it against the results contract. Fails loudly."""
    run_dir = Path(run_dir)
    for name in ("config.json", "summary.json", "per_sample.csv", "events.csv"):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"{run_dir}: missing {name}")

    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    for key in CONFIG_KEYS:
        if key not in config:
            raise KeyError(f"{run_dir}/config.json: missing key '{key}'")
    for key in SUMMARY_KEYS:
        if key not in summary:
            raise KeyError(f"{run_dir}/summary.json: missing key '{key}'")

    per_sample = pd.read_csv(run_dir / "per_sample.csv")
    if list(per_sample.columns) != PER_SAMPLE_COLUMNS:
        raise ValueError(f"{run_dir}/per_sample.csv: columns {list(per_sample.columns)}, "
                         f"expected {PER_SAMPLE_COLUMNS}")
    if len(per_sample) != summary["n"]:
        raise ValueError(f"{run_dir}: per_sample.csv has {len(per_sample)} rows, "
                         f"summary.json says n={summary['n']}")
    if not (per_sample["t"].to_numpy() == np.arange(len(per_sample))).all():
        raise ValueError(f"{run_dir}/per_sample.csv: column t is not 0..n-1 in order")

    events = pd.read_csv(run_dir / "events.csv")
    if list(events.columns) != EVENT_COLUMNS:
        raise ValueError(f"{run_dir}/events.csv: columns {list(events.columns)}, "
                         f"expected {EVENT_COLUMNS}")
    unknown = set(events["event"]) - set(EVENT_TYPES)
    if unknown:
        raise ValueError(f"{run_dir}/events.csv: unknown event types {sorted(unknown)}")

    run = Run(run_dir.name, run_dir, config, summary, per_sample, events)
    # The alarm column and the summary must tell the same story.
    if run.alarm_ts != [int(a) for a in summary["alarm_ts"]] or \
            len(run.alarm_ts) != summary["n_alarms"]:
        raise ValueError(f"{run_dir}: alarm column of per_sample.csv disagrees with "
                         f"n_alarms / alarm_ts in summary.json")
    return run


def load_runs(runs_dir: Path, skip_incomplete: bool = False) -> list[Run]:
    """Load every run folder under ``runs_dir`` (sorted by run_id).

    A folder without summary.json is a run that did not finish. By default this is an error;
    with ``skip_incomplete=True`` such folders are skipped and their names are printed.
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"runs folder not found: {runs_dir}")
    runs = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if skip_incomplete and not (d / "summary.json").is_file():
            print(f"[load_runs] skipping incomplete run: {d.name}")
            continue
        runs.append(load_run(d))
    if not runs:
        raise FileNotFoundError(f"no runs found in {runs_dir}")
    return runs


# ----------------------------------------------------------------------------------------------
# Sliding-window accuracy and kappa
# ----------------------------------------------------------------------------------------------
def _rolling_sum(x: np.ndarray, W: int) -> np.ndarray:
    """Sum of x over [t-W+1, t] for every t; NaN where the window does not fit (t < W-1)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= W:
        c = np.concatenate([[0.0], np.cumsum(x)])
        out[W - 1:] = c[W:] - c[:-W]
    return out


def windowed_accuracy(correct: np.ndarray, W: int = W_DEFAULT) -> np.ndarray:
    """acc_W(t) = fraction of correct predictions in the last W samples, ending at t."""
    if W < 1:
        raise ValueError("W must be >= 1")
    return _rolling_sum(correct, W) / W


def windowed_kappa(y: np.ndarray, y_hat: np.ndarray, W: int = W_DEFAULT) -> np.ndarray:
    """Cohen's kappa over the last W samples. Corrects accuracy for agreement by chance,
    which matters when one class dominates the window. NaN where p_e = 1."""
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    p_o = windowed_accuracy((y == y_hat).astype(int), W)
    p_e = np.zeros(len(y))
    for c in np.union1d(y, y_hat):
        # share of true labels equal to c, times share of predictions equal to c, in the window
        p_e = p_e + (_rolling_sum(y == c, W) / W) * (_rolling_sum(y_hat == c, W) / W)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(1 - p_e > _EPS, (p_o - p_e) / (1 - p_e), np.nan)


def cohen_kappa(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Cohen's kappa over the whole run."""
    y = np.asarray(y)
    return float(windowed_kappa(y, y_hat, len(y))[-1]) if len(y) else math.nan


# ----------------------------------------------------------------------------------------------
# Drop and recovery after each drift
# ----------------------------------------------------------------------------------------------
def pre_drift_level(correct: np.ndarray, d: int, W: int = W_DEFAULT) -> float:
    """Accuracy over the W samples just before the drift, [d-W, d-1]. NaN if d < W."""
    if d < W:
        return math.nan
    return float(np.mean(correct[d - W:d]))


DRIFT_COLUMNS = ["drift", "pre_level", "min_acc", "t_min", "drop", "recovery_time", "censored",
                 "no_drop", "too_early", "truncated"]


def drift_recovery(correct: np.ndarray, drift_points: list[int], W: int = W_DEFAULT,
                   H: int = H_DEFAULT, recovery_frac: float = RECOVERY_FRAC) -> pd.DataFrame:
    """One row per drift point with the drop and the recovery time (see module docstring).

    No drift points -> empty table (same columns). A drift with d < W gets NaN and
    too_early=True. ``recovery_time`` of a censored row is the observed length, a lower bound.
    """
    correct = np.asarray(correct)
    n = len(correct)
    acc = windowed_accuracy(correct, W)
    drifts = sorted(int(d) for d in drift_points)
    rows = []
    for i, d in enumerate(drifts):
        if not 0 <= d < n:
            raise ValueError(f"drift point {d} outside the stream (n={n})")
        # This drift is studied until the next one starts, or until the stream ends.
        end = drifts[i + 1] if i + 1 < len(drifts) else n
        row = dict.fromkeys(DRIFT_COLUMNS, math.nan)
        row.update(drift=d, censored=False, no_drop=False, too_early=d < W,
                   truncated=d + H > end)
        if d >= W:
            level = pre_drift_level(correct, d, W)
            hi = min(d + H, end)
            t_min = d + int(np.argmin(acc[d:hi]))       # first position of the minimum
            theta = recovery_frac * level
            row.update(pre_level=level, min_acc=float(acc[t_min]), t_min=t_min,
                       drop=level - float(acc[t_min]))
            if acc[t_min] >= theta - _EPS:
                row.update(recovery_time=0, no_drop=True)
            else:
                back = np.flatnonzero(acc[t_min:end] >= theta - _EPS)
                if len(back):
                    row.update(recovery_time=t_min + int(back[0]) - d)
                else:
                    row.update(recovery_time=end - d, censored=True)
        rows.append(row)
    return pd.DataFrame(rows, columns=DRIFT_COLUMNS)


KAPPA_DRIFT_COLUMNS = ["drift", "k_pre_level", "k_min", "k_t_min", "k_drop", "k_recovery_time",
                       "k_censored", "k_no_drop", "k_not_learned", "kappa_learn_before",
                       "kappa_post"]


def _kappa_between(y: np.ndarray, y_hat: np.ndarray, lo: int, hi: int) -> float:
    """Cohen's kappa over [lo, hi). NaN for an empty interval or when p_e = 1."""
    if hi <= lo:
        return math.nan
    return cohen_kappa(y[lo:hi], y_hat[lo:hi])


def kappa_drift_recovery(y: np.ndarray, y_hat: np.ndarray, drift_points: list[int],
                         W: int = W_DEFAULT, H: int = H_DEFAULT,
                         recovery_frac: float = KAPPA_RECOVERY_FRAC,
                         learn_len: int = LEARN_LEN, post_len: int = POST_LEN) -> pd.DataFrame:
    """Drop and recovery measured on windowed kappa (frozen definitions, DECISIONS.md 2026-12-01).

    One row per drift point d (sorted), same order as ``drift_recovery``:

    k_pre_level   L = kappa_W(d-1), i.e. kappa over [d-W, d-1]. NaN if d < W.
    k_drop        L - min kappa_W(t) for t in [d, d+H), cut at the next drift / end of stream;
                  k_t_min = first position of that minimum.
    k_recovery    t_rec - d, t_rec = first t >= t_min with kappa_W(t) >= recovery_frac * L,
                  searched up to the next drift / end. 0 if kappa_W(t_min) is already above the
                  threshold (k_no_drop). If never reached: CENSORED at (next drift or end) - d.
    k_not_learned L <= 0 (or L undefined because the window held one class only): the model had
                  not learned the concept, so a drop or a recovery means nothing. Drop and
                  recovery are then NaN, never 0.
    kappa_learn_before  kappa over [d-learn_len, d): "how well was the concept learned".
                  NaN if d < learn_len. Not cut at an earlier drift (drifts in our streams are
                  at least 3333 samples apart).
    kappa_post    kappa over [d, d+post_len), cut at the next drift / end of stream.

    Windows where kappa is undefined (p_e = 1) are NaN and are skipped by the min and by the
    recovery search (NaN >= threshold is False).
    """
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    n = len(y)
    kap = windowed_kappa(y, y_hat, W)
    drifts = sorted(int(d) for d in drift_points)
    rows = []
    for i, d in enumerate(drifts):
        if not 0 <= d < n:
            raise ValueError(f"drift point {d} outside the stream (n={n})")
        end = drifts[i + 1] if i + 1 < len(drifts) else n
        row = dict.fromkeys(KAPPA_DRIFT_COLUMNS, math.nan)
        row.update(drift=d, k_censored=False, k_no_drop=False, k_not_learned=False,
                   kappa_learn_before=_kappa_between(y, y_hat, d - learn_len, d)
                   if d >= learn_len else math.nan,
                   kappa_post=_kappa_between(y, y_hat, d, min(d + post_len, end)))
        if d >= W:
            level = float(kap[d - 1])
            row["k_pre_level"] = level
            segment = kap[d:min(d + H, end)]
            if not level > 0:                     # also catches NaN
                row["k_not_learned"] = True
            elif np.isnan(segment).all():
                pass                              # kappa undefined after the drift: leave NaN
            else:
                t_min = d + int(np.nanargmin(segment))
                theta = recovery_frac * level
                row.update(k_min=float(kap[t_min]), k_t_min=t_min,
                           k_drop=level - float(kap[t_min]))
                if kap[t_min] >= theta - _EPS:
                    row.update(k_recovery_time=0, k_no_drop=True)
                else:
                    with np.errstate(invalid="ignore"):
                        back = np.flatnonzero(kap[t_min:end] >= theta - _EPS)
                    if len(back):
                        row["k_recovery_time"] = t_min + int(back[0]) - d
                    else:
                        row.update(k_recovery_time=end - d, k_censored=True)
        rows.append(row)
    return pd.DataFrame(rows, columns=KAPPA_DRIFT_COLUMNS)


# ----------------------------------------------------------------------------------------------
# Structural metrics (from events.csv)
# ----------------------------------------------------------------------------------------------
def structural_counts_per_window(events: pd.DataFrame, n: int, W: int = W_DEFAULT) -> pd.DataFrame:
    """Rules created and removed in consecutive blocks [kW, (k+1)W). The last block may be
    shorter than W; ``window_len`` tells its real length."""
    starts = np.arange(0, n, W)
    out = pd.DataFrame({"window_start": starts,
                        "window_len": np.minimum(starts + W, n) - starts})
    block = events["t"].to_numpy(dtype=int) // W
    for name, kinds in (("created", CREATE_EVENTS), ("removed", REMOVAL_EVENTS)):
        mask = events["event"].isin(kinds).to_numpy()
        out[name] = np.bincount(block[mask], minlength=len(starts))[:len(starts)]
    return out


def _churn_between(events: pd.DataFrame, lo: int, hi: int) -> tuple[int, int]:
    """(created, removed) with lo <= t <= hi."""
    e = events[(events["t"] >= lo) & (events["t"] <= hi)]
    return int(e["event"].isin(CREATE_EVENTS).sum()), int(e["event"].isin(REMOVAL_EVENTS).sum())


ALARM_CHURN_COLUMNS = ["alarm", "created_after", "removed_after", "churn_after", "churn_before",
                       "net_rule_change", "truncated"]


def alarm_churn(events: pd.DataFrame | None, n_rules: np.ndarray, alarm_ts: list[int],
                Hc: int = HC_DEFAULT) -> pd.DataFrame:
    """Structural churn in the Hc samples after each alarm (one row per alarm).

    ``events=None`` means "events were not logged" (baseline): the event-based columns are NaN.
    ``net_rule_change`` only needs the n_rules column, so it is always available.
    ``truncated`` is True when the stream ends before a + Hc.
    """
    n = len(n_rules)
    rows = []
    for a in alarm_ts:
        row = dict.fromkeys(ALARM_CHURN_COLUMNS, math.nan)
        before = int(n_rules[a - 1]) if a > 0 else 0     # rules just before step a
        row.update(alarm=a, truncated=a + Hc > n - 1,
                   net_rule_change=int(n_rules[min(a + Hc, n - 1)]) - before)
        if events is not None:
            created, removed = _churn_between(events, a + 1, a + Hc)
            # Removals made by the response itself are logged at t = a.
            at_a = events[(events["t"] == a) & events["event"].isin(RESPONSE_REMOVALS)]
            removed += len(at_a)
            row.update(created_after=created, removed_after=removed,
                       churn_after=created + removed)
            if a >= Hc:
                row["churn_before"] = sum(_churn_between(events, a - Hc, a - 1))
        rows.append(row)
    return pd.DataFrame(rows, columns=ALARM_CHURN_COLUMNS)


SURVIVAL_COLUMNS = ["rule_id", "alarm", "t_create", "t_remove", "lifetime", "censored",
                    "removal_event"]


def rule_survival(events: pd.DataFrame, alarm_ts: list[int], n: int,
                  Hc: int = HC_DEFAULT) -> pd.DataFrame:
    """Fate of every rule created within Hc samples after an alarm (one row per rule).

    A rule is attributed to the most recent alarm before its creation. ``lifetime`` is the
    number of steps between creation and removal; for a rule never removed it is the time until
    the end of the stream and ``censored`` is True.

    Assumes that in a "merge" event rule_id is the rule that disappears (the newest one).
    """
    alarms = np.array(sorted(alarm_ts), dtype=int)
    ev = events.reset_index(drop=True)
    is_removal = ev["event"].isin(REMOVAL_EVENTS)
    rows = []
    for pos in np.flatnonzero(ev["event"].isin(CREATE_EVENTS).to_numpy()):
        t_c = int(ev.at[pos, "t"])
        k = np.searchsorted(alarms, t_c) - 1          # last alarm strictly before t_c
        if k < 0 or t_c > alarms[k] + Hc:
            continue                                   # not created shortly after an alarm
        rid = ev.at[pos, "rule_id"]
        # First removal of this rule logged after its creation (file order = time order).
        later = ev.index[(ev.index > pos) & is_removal & (ev["rule_id"] == rid)]
        if len(later):
            t_r = int(ev.at[later[0], "t"])
            rows.append([rid, int(alarms[k]), t_c, t_r, t_r - t_c, False,
                         ev.at[later[0], "event"]])
        else:
            rows.append([rid, int(alarms[k]), t_c, math.nan, n - t_c, True, None])
    return pd.DataFrame(rows, columns=SURVIVAL_COLUMNS)


def survival_summary(surv: pd.DataFrame, thresholds=SURVIVAL_THRESHOLDS) -> dict:
    """Fractions that summarise ``rule_survival``.

    frac_removed_same_step : rules deleted in the very step they were created (H1 signature).
    frac_survive_S         : rules that lived at least S steps, among the rules we could observe
                             for S steps (a rule created fewer than S steps before the end of the
                             stream and still alive is left out: we cannot know).
    All NaN when no rule was created after an alarm.
    """
    out = {"n_rules_after_alarm": len(surv), "frac_removed_same_step": math.nan}
    out.update({f"frac_survive_{S}": math.nan for S in thresholds})
    if len(surv):
        life = surv["lifetime"].to_numpy(dtype=float)
        cens = surv["censored"].to_numpy(dtype=bool)
        out["frac_removed_same_step"] = float(np.mean(~cens & (life == 0)))
        for S in thresholds:
            observable = ~cens | (life >= S)
            if observable.any():
                out[f"frac_survive_{S}"] = float(np.mean(life[observable] >= S))
    return out


LIFETIME_COLUMNS = ["rule_id", "t_create", "t_remove", "lifetime", "censored"]


def rule_lifetimes(events: pd.DataFrame, n: int) -> pd.DataFrame:
    """Creation step, first removal step and lifetime of EVERY rule created in the run.

    One pass over events.csv (file order = time order), so it stays fast on real runs with
    ~18 000 events. A rule never removed is censored with lifetime n - t_create. As in
    ``rule_survival``, a "merge" removes the rule named in rule_id (the absorbed one).
    """
    alive: dict[int, int] = {}
    rows = []
    for t, kind, rid in zip(events["t"].to_numpy(dtype=int), events["event"].to_numpy(),
                            events["rule_id"].to_numpy(dtype=int)):
        if kind in CREATE_EVENTS:
            alive[rid] = t
        elif kind in REMOVAL_EVENTS and rid in alive:
            t_c = alive.pop(rid)
            rows.append([rid, t_c, t, t - t_c, False])
    rows += [[rid, t_c, math.nan, n - t_c, True] for rid, t_c in alive.items()]
    return pd.DataFrame(rows, columns=LIFETIME_COLUMNS).sort_values(
        ["t_create", "rule_id"], kind="stable").reset_index(drop=True)


DRIFT_STRUCTURE_COLUMNS = ["drift", "created_after_drift", "removed_after_drift",
                           "frac_new_removed_same_step", "frac_new_alive_100"]


def drift_structure(events: pd.DataFrame | None, drift_points: list[int], n: int,
                    length: int = STRUCT_LEN, alive_after: int = ALIVE_AFTER) -> pd.DataFrame:
    """Structural change after each drift d, over [d, d+length) (cut at the end of the stream).

    created / removed: create events and removal events (remove_cap, merge, prune, reset_remove)
    in that interval; removals made by an oracle response at step d are included.
    frac_new_removed_same_step: among the rules created in the interval, share deleted in the
    step they were created (the H1 signature). frac_new_alive_100: share that lived at least
    ``alive_after`` samples, among those we can observe that long (see survival_summary).
    ``events=None`` (baseline, not instrumented): everything NaN.
    """
    rows = []
    life = rule_lifetimes(events, n) if events is not None else None
    for d in sorted(int(x) for x in drift_points):
        row = dict.fromkeys(DRIFT_STRUCTURE_COLUMNS, math.nan)
        row["drift"] = d
        if events is not None:
            hi = min(d + length, n)
            created, removed = _churn_between(events, d, hi - 1)
            row.update(created_after_drift=created, removed_after_drift=removed)
            new = life[(life["t_create"] >= d) & (life["t_create"] < hi)]
            if len(new):
                s = survival_summary(new, thresholds=(alive_after,))
                row["frac_new_removed_same_step"] = s["frac_removed_same_step"]
                row["frac_new_alive_100"] = s[f"frac_survive_{alive_after}"]
        rows.append(row)
    return pd.DataFrame(rows, columns=DRIFT_STRUCTURE_COLUMNS)


def removal_ages(events: pd.DataFrame) -> pd.DataFrame:
    """The removal events with the age of the rule when it was removed (t, event, rule_id,
    rule_age). Empty table when nothing was removed."""
    return events.loc[events["event"].isin(REMOVAL_EVENTS),
                      ["t", "event", "rule_id", "rule_age"]].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Alarms
# ----------------------------------------------------------------------------------------------
ALARM_COLUMNS = ["alarm", "is_false", "drift", "delay", "acc_before", "acc_after", "delta"]


def classify_alarms(alarm_ts: list[int], drift_points: list[int], drift_type: str, n: int,
                    detect_horizon: int = DETECT_HORIZON) -> tuple[pd.DataFrame, int | float]:
    """Label each alarm as detection or false alarm. Returns (table, number of missed drifts).

    The first alarm in [d, d + detect_horizon) (cut at the next drift) detects drift d; every
    other alarm is false. "none": all alarms are false. "unknown" / "incremental": there is no
    single known change point, so is_false is NaN and the number of missed drifts is NaN.
    """
    alarms = sorted(int(a) for a in alarm_ts)
    table = pd.DataFrame({"alarm": alarms, "is_false": math.nan, "drift": math.nan,
                          "delay": math.nan}, dtype=object)
    if drift_type in ("unknown", "incremental"):
        return table, math.nan
    table["is_false"] = True
    drifts = sorted(int(d) for d in drift_points)
    missed = 0
    for i, d in enumerate(drifts):
        end = min(d + detect_horizon, drifts[i + 1] if i + 1 < len(drifts) else n)
        hits = [k for k, a in enumerate(alarms) if d <= a < end]
        if hits:
            table.loc[hits[0], ["is_false", "drift", "delay"]] = [False, d, alarms[hits[0]] - d]
        else:
            missed += 1
    return table, missed


def alarm_accuracy_change(correct: np.ndarray, alarm_ts: list[int],
                          W: int = W_DEFAULT) -> pd.DataFrame:
    """Accuracy over the W samples after each alarm minus accuracy over the W samples up to and
    including the alarm. For a false alarm this is its cost (negative = the response hurt).
    NaN when one of the two windows does not fit in the stream."""
    correct = np.asarray(correct)
    n = len(correct)
    rows = []
    for a in alarm_ts:
        if a - W + 1 < 0 or a + W > n - 1:
            rows.append([a, math.nan, math.nan, math.nan])
        else:
            before = float(np.mean(correct[a - W + 1:a + 1]))
            after = float(np.mean(correct[a + 1:a + W + 1]))
            rows.append([a, before, after, after - before])
    return pd.DataFrame(rows, columns=["alarm", "acc_before", "acc_after", "delta"])


# ----------------------------------------------------------------------------------------------
# Per-run tables (what experiments/analyze.py concatenates over all runs)
# ----------------------------------------------------------------------------------------------
def _id_columns(run: Run) -> dict:
    return {"run_id": run.run_id, "stream": run.stream, "seed": run.seed,
            "variant": run.variant, "trigger": run.trigger, "drift_type": run.drift_type}


def drift_table(run: Run, W: int = W_DEFAULT, H: int = H_DEFAULT,
                recovery_frac: float = RECOVERY_FRAC) -> pd.DataFrame:
    """One row per drift of one run: the accuracy version (drift_recovery), the kappa version
    (kappa_drift_recovery, the main one since 1 Dec) and the structure after the drift
    (drift_structure), with the identifying columns in front."""
    table = drift_recovery(run.correct, run.drift_points, W, H, recovery_frac)
    kap = kappa_drift_recovery(run.y, run.y_hat, run.drift_points, W, H)
    struct = drift_structure(run.events if run.events_available else None, run.drift_points,
                             run.n)
    table = pd.concat([table, kap.drop(columns="drift"), struct.drop(columns="drift")], axis=1)
    for i, (k, v) in enumerate(_id_columns(run).items()):
        table.insert(i, k, v)
    return table


def alarm_table(run: Run, W: int = W_DEFAULT, Hc: int = HC_DEFAULT,
                detect_horizon: int = DETECT_HORIZON) -> pd.DataFrame:
    """One row per alarm of one run: classification, accuracy change and churn."""
    alarms = run.alarm_ts
    cls, _ = classify_alarms(alarms, run.drift_points, run.drift_type, run.n, detect_horizon)
    acc = alarm_accuracy_change(run.correct, alarms, W)
    churn = alarm_churn(run.events if run.events_available else None, run.n_rules, alarms, Hc)
    table = pd.concat([cls, acc.drop(columns="alarm"), churn.drop(columns="alarm")], axis=1)
    for i, (k, v) in enumerate(_id_columns(run).items()):
        table.insert(i, k, v)
    return table


def _nanmean(values) -> float:
    """Mean ignoring NaN; NaN (without a warning) when there is nothing to average."""
    v = pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").dropna()
    return float(v.mean()) if len(v) else math.nan


def run_summary(run: Run, W: int = W_DEFAULT, H: int = H_DEFAULT, Hc: int = HC_DEFAULT,
                recovery_frac: float = RECOVERY_FRAC, detect_horizon: int = DETECT_HORIZON,
                thresholds=SURVIVAL_THRESHOLDS) -> dict:
    """All metrics of one run as one flat row (dict). Averages are over the drifts / alarms of
    the run; a metric that does not apply to the run is NaN."""
    ps = run.per_sample
    out = _id_columns(run)
    out["n"] = run.n
    out["scaling"] = run.scaling
    out["max_rules"] = run.max_rules
    # Whole-stream metrics from eval_start on (warm-up rows left out, see Run.eval_start).
    s = run.eval_start
    out["eval_start"] = s
    out["accuracy"] = float(ps["correct"].iloc[s:].mean())
    out["kappa"] = cohen_kappa(ps["y"].to_numpy()[s:], ps["y_hat"].to_numpy()[s:])
    out["mean_n_rules"] = float(ps["n_rules"].mean())

    # --- drop and recovery (drifts that are too early are left out of the averages) ---
    dr = drift_table(run, W, H, recovery_frac)
    ok = dr[~dr["too_early"].astype(bool)]
    out["n_drifts"] = len(dr)
    out["n_drifts_evaluated"] = len(ok)
    out["mean_pre_level"] = _nanmean(ok["pre_level"])
    out["mean_drop"] = _nanmean(ok["drop"])
    out["mean_recovery_time"] = _nanmean(ok["recovery_time"])   # censored rows: lower bound
    out["n_censored"] = int(ok["censored"].astype(bool).sum())
    out["frac_censored"] = out["n_censored"] / len(ok) if len(ok) else math.nan
    # Kappa version (main metric). Drifts where the concept was not learned (L <= 0) have NaN
    # drop/recovery and are therefore left out of these means; they are counted separately.
    learned = ok[~ok["k_not_learned"].astype(bool)]
    out["n_not_learned"] = int(ok["k_not_learned"].astype(bool).sum())
    out["mean_k_pre_level"] = _nanmean(ok["k_pre_level"])
    out["mean_k_drop"] = _nanmean(learned["k_drop"])
    out["mean_k_recovery_time"] = _nanmean(learned["k_recovery_time"])  # censored: lower bound
    out["n_k_censored"] = int(learned["k_censored"].astype(bool).sum())
    out["mean_kappa_learn_before"] = _nanmean(dr["kappa_learn_before"])
    out["mean_kappa_post"] = _nanmean(dr["kappa_post"])
    for col in ["created_after_drift", "removed_after_drift", "frac_new_removed_same_step",
                "frac_new_alive_100"]:
        out[f"mean_{col}"] = _nanmean(dr[col])

    # --- alarms ---
    at = alarm_table(run, W, Hc, detect_horizon)
    _, missed = classify_alarms(run.alarm_ts, run.drift_points, run.drift_type, run.n,
                                detect_horizon)
    classified = run.drift_type not in ("unknown", "incremental")
    false = at[at["is_false"] == True] if classified else at.iloc[0:0]   # noqa: E712
    out["n_alarms"] = len(at)
    # See "Random, never fired" in the module docstring.
    out["random_never_fired"] = bool(run.trigger == "random" and len(at) == 0)
    out["n_false_alarms"] = len(false) if classified else math.nan
    out["n_detected"] = int((at["is_false"] == False).sum()) if classified else math.nan  # noqa: E712
    out["n_missed"] = missed
    out["mean_detection_delay"] = _nanmean(at["delay"])
    out["mean_false_alarm_delta"] = _nanmean(false["delta"])
    out["mean_alarm_delta"] = _nanmean(at["delta"])

    # --- structure ---
    out["mean_net_rule_change"] = _nanmean(at["net_rule_change"])
    nan_keys = ["total_created", "total_removed", "total_churn", "mean_churn_after_alarm",
                "mean_churn_before_alarm", "median_removal_age", "n_rules_after_alarm",
                "frac_removed_same_step"] + [f"frac_survive_{S}" for S in thresholds]
    if run.events_available:
        ev = run.events
        out["total_created"] = int(ev["event"].isin(CREATE_EVENTS).sum())
        out["total_removed"] = int(ev["event"].isin(REMOVAL_EVENTS).sum())
        out["total_churn"] = out["total_created"] + out["total_removed"]
        out["mean_churn_after_alarm"] = _nanmean(at["churn_after"])
        out["mean_churn_before_alarm"] = _nanmean(at["churn_before"])
        ages = removal_ages(ev)["rule_age"]
        out["median_removal_age"] = float(ages.median()) if len(ages) else math.nan
        out.update(survival_summary(rule_survival(ev, run.alarm_ts, run.n, Hc), thresholds))
    else:
        out.update(dict.fromkeys(nan_keys, math.nan))

    # --- cost ---
    out["us_per_sample"] = float(run.summary["us_per_sample"])
    mem = run.summary["peak_mem_kb"]          # null when memory was not measured in this run
    out["peak_mem_kb"] = float(mem) if mem is not None else math.nan
    return out


def summarize_runs(runs: list[Run], **params) -> pd.DataFrame:
    """run_summary of every run, one row per run."""
    return pd.DataFrame([run_summary(r, **params) for r in runs])
