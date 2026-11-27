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
    """drift_recovery of one run, with the identifying columns in front."""
    table = drift_recovery(run.correct, run.drift_points, W, H, recovery_frac)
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
    out["accuracy"] = float(ps["correct"].mean())
    out["kappa"] = cohen_kappa(ps["y"].to_numpy(), ps["y_hat"].to_numpy())
    out["mean_n_rules"] = float(ps["n_rules"].mean())

    # --- drop and recovery (drifts that are too early are left out of the averages) ---
    dr = drift_recovery(run.correct, run.drift_points, W, H, recovery_frac)
    ok = dr[~dr["too_early"].astype(bool)]
    out["n_drifts"] = len(dr)
    out["n_drifts_evaluated"] = len(ok)
    out["mean_pre_level"] = _nanmean(ok["pre_level"])
    out["mean_drop"] = _nanmean(ok["drop"])
    out["mean_recovery_time"] = _nanmean(ok["recovery_time"])   # censored rows: lower bound
    out["n_censored"] = int(ok["censored"].astype(bool).sum())
    out["frac_censored"] = out["n_censored"] / len(ok) if len(ok) else math.nan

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
