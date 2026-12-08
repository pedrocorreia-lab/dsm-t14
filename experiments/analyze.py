"""Run the whole analysis over finished runs (WS-C).

    .\\.venv\\Scripts\\python.exe -m experiments.analyze --runs results/runs --out results

Final design (1 Dec), with the rule-cap table:

    .\\.venv\\Scripts\\python.exe -m experiments.analyze --runs results/runs_warmup
        --out results/analysis_warmup --maxrules results/runs_warmup_maxrules10
        results/runs_warmup_maxrules20 results/runs_warmup_maxrules50
        --timing results/runs_warmup_timing

Reads every run folder under --runs and writes, under --out:

  tables/metrics_per_run.csv         one row per run, every metric (metrics.run_summary)
  tables/drift_metrics.csv           one row per run and drift: drop, recovery time, flags
  tables/alarm_metrics.csv           one row per run and alarm: false?, delay, churn, cost
  tables/friedman_within_streams.csv Friedman test + average ranks, per stream and metric
  tables/wilcoxon_vs_control.csv     Wilcoxon + Holm + Cliff's delta against the control
  tables/friedman_across_streams.csv Friedman over the stream means + ranks + CD, per metric
  tables/oracle_metrics_per_run.csv  the oracle runs + the control runs they are compared with
  tables/friedman_oracle.csv         } "recovers better": oracle runs vs the control (R0 of the
  tables/wilcoxon_oracle_vs_control.csv }  main trigger), on kappa after / drop / recovery
  tables/maxrules_per_run.csv        (with --maxrules) runs of the rule-cap analysis
  tables/*.tex                       LaTeX (booktabs) tables for the paper, including
                                     maxrules.tex (with --maxrules),
                                     rule_survival.tex (H1: fate of rules created after an alarm),
                                     learn_before.tex (kappa before the drift, main trigger) and
                                     recovery_oracle.tex (recovery after it, oracle trigger)
  figures/*.pdf                      kappa and accuracy around the drift, number of rules, churn,
                                     recovery box plots (per stream), kappa around the drift
                                     for the oracle runs, critical-difference diagrams

Kappa is the main metric since 1 Dec (docs/DECISIONS.md); the accuracy versions stay as
secondary outputs.

The CSV files contain ALL runs. The comparisons between variants (statistics, LaTeX tables,
figures) use one trigger only (--trigger, default adwin) plus the baseline, because mixing
triggers would compare different experiments. A folder with baseline runs only (the
whole-stream scaling reference, results/runs_global) gets the three CSV files and nothing else.

Existing outputs are never replaced unless --force is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.analysis import metrics as m
from src.analysis import plots, stats, tables

# Metrics that are compared between variants: (column of metrics_per_run, higher is better?,
# decimals in the LaTeX table, caption).
COMPARED = [
    # Main metrics since 1 Dec (kappa, DECISIONS.md); the accuracy versions stay as secondary.
    ("kappa", True, 3, "Cohen's $\\kappa$ after the warm-up (mean $\\pm$ std over seeds)."),
    ("mean_kappa_post", True, 3,
     "Cohen's $\\kappa$ over the 2000 samples after the drift (mean $\\pm$ std over seeds)."),
    ("mean_k_drop", False, 3,
     "Drop of windowed $\\kappa$ after the drift (mean $\\pm$ std over seeds)."),
    ("mean_k_recovery_time", False, 0,
     "Recovery time on windowed $\\kappa$ in samples (threshold $0.9L$; mean $\\pm$ std over "
     "seeds; censored runs enter as lower bounds)."),
    ("accuracy", True, 3, "Prequential accuracy (mean $\\pm$ std over seeds)."),
    ("mean_recovery_time", False, 0,
     "Recovery time in samples (mean $\\pm$ std over seeds; censored runs enter as lower bounds)."),
    ("mean_drop", False, 3, "Accuracy drop after the drift (mean $\\pm$ std over seeds)."),
    ("mean_churn_after_alarm", False, 2,
     "Rules created plus removed after an alarm (mean $\\pm$ std over seeds)."),
    ("mean_false_alarm_delta", True, 3,
     "Accuracy change after a false alarm (mean $\\pm$ std over seeds)."),
    ("us_per_sample", False, 1, "Runtime per sample in microseconds (mean $\\pm$ std over seeds)."),
]

# "Recovers better after the drift": compared on the ORACLE runs, where every response fires
# exactly at the drift point, so before the drift each oracle run is the R0 run (DECISIONS.md).
# (column, higher is better?, header, decimals)
ORACLE_COMPARED = [
    ("mean_kappa_post", True, "$\\kappa$ after", 3),
    ("mean_k_drop", False, "$\\kappa$ drop", 3),
    ("mean_k_recovery_time", False, "Recovery", 0),
]
KEYS = [("stream", "Stream"), ("variant", "Variant")]


# Rule-cap analysis (DECISIONS.md: max_rules 5 / 10 / 20 / 50). (column, header, decimals)
MAXRULES_COLUMNS = [
    ("mean_kappa_learn_before", "$\\kappa$ before", 3),
    ("mean_kappa_post", "$\\kappa$ after", 3),
    ("mean_created_after_drift", "Created", 0),
    ("mean_frac_new_removed_same_step", "Removed same step", 2),
    ("mean_frac_new_alive_100", "Alive $\\geq$100", 2),
    ("us_per_sample", "$\\mu$s/sample", 1),
]


def maxrules_summary(main: pd.DataFrame, maxrules_dirs: list[Path], timing_dir: Path | None,
                     trigger: str, W: int, H: int, Hc: int,
                     skip_incomplete: bool) -> pd.DataFrame:
    """One row per run of the rule-cap analysis.

    The max_rules folders (one per value, e.g. results/runs_warmup_maxrules10) give the runs
    with more rules; the main runs give max_rules = 5 for the same (stream, variant) pairs.
    Runtime: the main runs were made in parallel (--jobs 6), so their us_per_sample is NOT
    comparable and is replaced by the one of the sequential timing run (same stream, variant,
    seed) from ``timing_dir``, or NaN without it. The max_rules folders were run with --jobs 1.
    """
    frames = []
    for d in maxrules_dirs:
        print(f"[analyze] max_rules: loading {d} ...")
        frames.append(m.summarize_runs(m.load_runs(d, skip_incomplete=skip_incomplete),
                                       W=W, H=H, Hc=Hc))
    extra = pd.concat(frames, ignore_index=True)
    extra = extra[extra["trigger"] == trigger]
    pairs = set(zip(extra["stream"], extra["variant"]))
    in_pairs = pd.Series([p in pairs for p in zip(main["stream"], main["variant"])],
                         index=main.index)
    base = main[(main["trigger"] == trigger) & (main["max_rules"] == m.DEFAULT_MAX_RULES)
                & in_pairs].copy()
    base["us_per_sample"] = float("nan")
    if timing_dir is not None:
        timing = m.summarize_runs(m.load_runs(timing_dir, skip_incomplete=skip_incomplete),
                                  W=W, H=H, Hc=Hc)
        timing = timing[timing["max_rules"] == m.DEFAULT_MAX_RULES]
        us = {(s, v, k): u for s, v, k, u in
              zip(timing["stream"], timing["variant"], timing["seed"], timing["us_per_sample"])}
        base["us_per_sample"] = [us.get(key, float("nan")) for key in
                                 zip(base["stream"], base["variant"], base["seed"])]
    both = pd.concat([base, extra], ignore_index=True)
    dup = both.duplicated(["stream", "variant", "max_rules", "seed"])
    if dup.any():
        raise ValueError("the same (stream, variant, max_rules, seed) appears twice in the "
                         f"max_rules analysis, e.g. {both.loc[dup, 'run_id'].iloc[0]}; "
                         "is max_rules = 5 also in one of the --maxrules folders?")
    return both


def oracle_set(summary: pd.DataFrame, control: str, trigger: str) -> pd.DataFrame:
    """Oracle runs plus the control (R0) runs of the main trigger, on the streams that have
    oracle runs. There is no R0/oracle run: R0 never changes the model, so R0 with any trigger
    is the same model, and its runs of the main trigger serve as the paired control (same
    stream and seed)."""
    is_oracle = summary["trigger"] == "oracle"
    streams = set(summary.loc[is_oracle, "stream"])
    ctrl = (summary["variant"] == control) & (summary["trigger"] == trigger)
    return summary[(is_oracle | ctrl) & summary["stream"].isin(streams)]


def _existing_outputs(out: Path) -> list[Path]:
    found = []
    for sub in ("tables", "figures"):
        if (out / sub).is_dir():
            found += [p for p in (out / sub).iterdir() if p.is_file() and p.name != ".gitkeep"]
    return found


def _write_csv(df: pd.DataFrame, path: Path, written: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    written.append(path)


def analyze(runs_dir: Path, out: Path, trigger: str = "adwin", control: str = stats.CONTROL,
            W: int = m.W_DEFAULT, H: int = m.H_DEFAULT, Hc: int = m.HC_DEFAULT,
            force: bool = False, skip_incomplete: bool = False,
            maxrules_dirs: list[Path] | tuple = (), timing_dir: Path | None = None) -> list[Path]:
    """Do everything described in the module docstring; return the list of files written.

    ``maxrules_dirs`` (optional): run folders with more rules (one per max_rules value); they
    are put next to the max_rules = 5 runs of ``runs_dir`` in maxrules.tex / maxrules_per_run.csv.
    ``timing_dir`` (optional): the sequential timing runs, source of us/sample for max_rules = 5.
    """
    runs_dir, out = Path(runs_dir), Path(out)
    if timing_dir and not maxrules_dirs:
        raise ValueError("--timing is only used by the max_rules table: pass --maxrules too")
    existing = _existing_outputs(out)
    if existing and not force:
        raise FileExistsError(
            f"{len(existing)} analysis output(s) already exist under {out} "
            f"(e.g. {existing[0].name}); pass --force to replace them")

    written: list[Path] = []
    tdir, fdir = out / "tables", out / "figures"

    # ---- 1. load and compute the per-run metrics -------------------------------------------
    print(f"[analyze] loading runs from {runs_dir} ...")
    runs = m.load_runs(runs_dir, skip_incomplete=skip_incomplete)
    print(f"[analyze] {len(runs)} runs; computing metrics (W={W}, H={H}, Hc={Hc}) ...")
    summary = m.summarize_runs(runs, W=W, H=H, Hc=Hc)
    drifts = pd.concat([m.drift_table(r, W, H) for r in runs], ignore_index=True)
    alarms = pd.concat([m.alarm_table(r, W, Hc) for r in runs], ignore_index=True)
    _write_csv(summary, tdir / "metrics_per_run.csv", written)
    _write_csv(drifts, tdir / "drift_metrics.csv", written)
    _write_csv(alarms, tdir / "alarm_metrics.csv", written)

    # A folder with ONLY baseline runs (results/runs_global, the reproduction reference with
    # whole-stream scaling) has no variants to compare: the per-run CSV files above are its
    # whole output. Stop here on purpose, with a message, instead of the "no runs with trigger"
    # error below, which is kept for folders where the compared runs are really missing.
    if all(r.variant == "baseline" for r in runs):
        print(f"[analyze] only baseline runs in {runs_dir}: per-run tables written, "
              f"no comparison between variants (nothing to compare)")
        print(f"[analyze] done: {len(written)} files written under {out}")
        return written

    # ---- 2. the comparison set: one trigger + the baseline ---------------------------------
    # Random runs that never fired are copies of R0 (metrics module docstring, "Random, never
    # fired"): they stay in the CSV files, flagged, but are left out of every comparison.
    never_fired = set(summary.loc[summary["random_never_fired"].astype(bool), "run_id"])
    if never_fired and trigger == "random":
        print(f"[analyze] {len(never_fired)} random run(s) never fired (R0/adwin had 0 alarms) "
              f"and are left out of the comparisons: {sorted(never_fired)}")

    def in_set(variant: str, trig: str, run_id: str) -> bool:
        return (trig == trigger or variant == "baseline") and run_id not in never_fired

    sel_runs = [r for r in runs if in_set(r.variant, r.trigger, r.run_id)]
    if not any(r.trigger == trigger for r in sel_runs):
        raise ValueError(f"no runs with trigger '{trigger}' left to compare in {runs_dir}; "
                         f"triggers found: {sorted({r.trigger for r in runs})}"
                         + (f"; {len(never_fired)} random run(s) never fired" if never_fired else ""))
    keep = [in_set(v, t, i) for v, t, i in
            zip(summary["variant"], summary["trigger"], summary["run_id"])]
    sel = summary[keep]
    sel_drifts = drifts[[in_set(v, t, i) for v, t, i in
                         zip(drifts["variant"], drifts["trigger"], drifts["run_id"])]]
    streams = sorted(sel["stream"].unique())

    # ---- 3. LaTeX tables of means ----------------------------------------------------------
    for metric, higher, decimals, caption in COMPARED:
        text = tables.metric_table(sel, metric, caption, f"tab:{metric}", decimals, higher)
        written.append(tables.write_table(text, tdir / f"{metric}.tex", force))
    # H1: fate of the rules created after an alarm (only variants with event data).
    if sel["n_rules_after_alarm"].notna().any():
        text = tables.survival_table(
            sel, f"Rules created within {Hc} samples after an alarm: number per run, fraction "
                 f"deleted in the step they were created, and fractions that lived at least "
                 f"{' / '.join(str(S) for S in m.SURVIVAL_THRESHOLDS)} samples "
                 f"(mean $\\pm$ std over seeds). R0 shows the baseline's own behaviour (H1).",
            "tab:rule_survival", thresholds=m.SURVIVAL_THRESHOLDS)
        written.append(tables.write_table(text, tdir / "rule_survival.tex", force))
    else:
        print("[analyze] no rule created after an alarm in the compared runs: "
              "rule_survival.tex not written")

    # ---- 4. statistics ---------------------------------------------------------------------
    # The baseline is left out of the tests: it is the same model as R0 (identical accuracy)
    # and it has no event-based metrics.
    tested = sel[sel["variant"] != "baseline"]
    with_control = [s for s in streams
                    if control in set(tested.loc[tested["stream"] == s, "variant"])
                    and tested.loc[tested["stream"] == s, "variant"].nunique() >= 2]
    skipped = sorted(set(streams) - set(with_control))
    if skipped:
        print(f"[analyze] no tests against '{control}' for {skipped}: they need runs of "
              f"'{control}' and of at least one other variant")
    friedman_all, pairwise_all, across_rows = [], [], []
    for metric, higher, decimals, _ in COMPARED:
        if with_control:
            fr, pw = stats.compare_within_streams(tested, metric, higher, control,
                                                  streams=with_control)
            friedman_all.append(fr)
            pairwise_all.append(pw)
        # Across streams: only the variants that exist, and only streams that have them all.
        matrix = stats.stream_matrix(tested, metric)
        if matrix.shape[0] >= 2 and matrix.shape[1] >= 3:
            res = stats.compare_across_streams(tested[tested["stream"].isin(matrix.index)],
                                               metric, higher)
            row = {"metric": metric, "n_streams": len(matrix), **res["friedman"],
                   "cd": res["cd"]}
            row.update({f"rank_{v}": float(r) for v, r in res["ranks"].items()})
            across_rows.append(row)
            if metric in ("kappa", "accuracy"):
                written.append(plots.plot_cd_diagram(res["ranks"], res["nemenyi"],
                                                     fdir / f"cd_{metric}.pdf", force))
        else:
            print(f"[analyze] across-stream test skipped for {metric}: needs >= 2 streams with "
                  f">= 3 variants, found {matrix.shape[0]} stream(s) x {matrix.shape[1]} variant(s)")
    if friedman_all:
        _write_csv(pd.concat(friedman_all, ignore_index=True),
                   tdir / "friedman_within_streams.csv", written)
        pairwise = pd.concat(pairwise_all, ignore_index=True)
        _write_csv(pairwise, tdir / "wilcoxon_vs_control.csv", written)
        for metric, name, what in (("mean_k_recovery_time", "wilcoxon_k_recovery",
                                    "Recovery time on windowed $\\kappa$"),
                                   ("mean_recovery_time", "wilcoxon_recovery", "Recovery time")):
            rec = pairwise[pairwise["metric"] == metric]
            if len(rec):
                text = tables.pairwise_table(
                    rec, f"{what}: Wilcoxon signed-rank test against {control} "
                         f"(Holm-corrected).", f"tab:{name}", decimals=0)
                written.append(tables.write_table(text, tdir / f"{name}.tex", force))
    if across_rows:
        _write_csv(pd.DataFrame(across_rows), tdir / "friedman_across_streams.csv", written)

    # ---- 5. "learns better before the drift" vs "recovers better after it" ----------------
    # Before: kappa over the 1000 samples before the drift, in the runs of the main trigger
    # (ADWIN also fires before the drift, so the responses change the model there too).
    drifting = sel[sel["n_drifts"] > 0]
    if drifting["mean_kappa_learn_before"].notna().any():
        text = tables.columns_table(
            drifting, KEYS,
            [("mean_kappa_learn_before", "$\\kappa$ before", 3), ("n_alarms", "Alarms", 1),
             ("mean_detection_delay", "Delay", 0)],
            f"Learning before the drift ({trigger} runs): Cohen's $\\kappa$ over the "
            f"{m.LEARN_LEN} samples before the drift, number of alarms per run and detection "
            f"delay (mean $\\pm$ std over seeds).", "tab:learn_before")
        written.append(tables.write_table(text, tdir / "learn_before.tex", force))
    # After: oracle runs, where the response fires exactly at the drift point.
    orc = oracle_set(summary[~summary["run_id"].isin(never_fired)], control, trigger)
    if (orc["trigger"] == "oracle").any():
        _write_csv(orc, tdir / "oracle_metrics_per_run.csv", written)
        text = tables.columns_table(
            orc, KEYS,
            [(c, h, dec) for c, _, h, dec in ORACLE_COMPARED]
            + [("n_k_censored", "Censored", 1), ("mean_kappa_learn_before", "$\\kappa$ before", 3)],
            f"Recovery after the drift with the oracle trigger (responses fire exactly at the "
            f"drift; {control} = no response, from its {trigger} runs). Mean $\\pm$ std over "
            f"seeds; censored recoveries enter as lower bounds.", "tab:recovery_oracle")
        written.append(tables.write_table(text, tdir / "recovery_oracle.tex", force))
        o_streams = sorted(s for s in orc["stream"].unique()
                           if control in set(orc.loc[orc["stream"] == s, "variant"])
                           and orc.loc[orc["stream"] == s, "variant"].nunique() >= 2)
        fr_o, pw_o = [], []
        for metric, higher, _, _ in ORACLE_COMPARED:
            if o_streams:
                fr, pw = stats.compare_within_streams(orc, metric, higher, control,
                                                      streams=o_streams)
                fr_o.append(fr)
                pw_o.append(pw)
        if fr_o:
            _write_csv(pd.concat(fr_o, ignore_index=True), tdir / "friedman_oracle.csv", written)
            _write_csv(pd.concat(pw_o, ignore_index=True),
                       tdir / "wilcoxon_oracle_vs_control.csv", written)
        orc_ids = set(orc["run_id"])
        orc_runs = [r for r in runs if r.run_id in orc_ids]
        for stream in sorted(orc["stream"].unique()):
            written.append(plots.plot_accuracy_around_drift(
                orc_runs, stream, fdir / f"kappa_oracle_{stream}.pdf", W=W, force=force,
                metric="kappa"))
    else:
        print("[analyze] no oracle runs: recovery_oracle.tex not written")

    # ---- 5b. rule cap: max_rules = 5 next to the folders with more rules --------------------
    if maxrules_dirs:
        mr = maxrules_summary(summary, [Path(p) for p in maxrules_dirs],
                              Path(timing_dir) if timing_dir else None, trigger, W, H, Hc,
                              skip_incomplete)
        _write_csv(mr, tdir / "maxrules_per_run.csv", written)
        text = tables.columns_table(
            mr, KEYS + [("max_rules", "Max rules")], MAXRULES_COLUMNS,
            f"Effect of the rule cap ({trigger} runs): Cohen's $\\kappa$ over the {m.LEARN_LEN} "
            f"samples before and the {m.POST_LEN} samples after the drift, rules created in the "
            f"{m.STRUCT_LEN} samples after the drift, share of them deleted in the step they were "
            f"created and share alive {m.ALIVE_AFTER} samples later, and runtime per sample from "
            f"sequential runs (mean $\\pm$ std over seeds).", "tab:maxrules")
        written.append(tables.write_table(text, tdir / "maxrules.tex", force))

    # ---- 6. figures per stream -------------------------------------------------------------
    for stream in streams:
        print(f"[analyze] figures for {stream} ...")
        written.append(plots.plot_accuracy_around_drift(
            sel_runs, stream, fdir / f"kappa_{stream}.pdf", W=W, force=force, metric="kappa"))
        written.append(plots.plot_accuracy_around_drift(
            sel_runs, stream, fdir / f"accuracy_{stream}.pdf", W=W, force=force))
        written.append(plots.plot_n_rules(sel_runs, stream, fdir / f"n_rules_{stream}.pdf",
                                          force=force))
        of_stream = sel[sel["stream"] == stream]
        if of_stream["mean_churn_after_alarm"].notna().any():
            written.append(plots.plot_churn(sel, stream, fdir / f"churn_{stream}.pdf",
                                            force=force))
        if sel_drifts.loc[sel_drifts["stream"] == stream, "recovery_time"].notna().any():
            written.append(plots.plot_recovery_boxplot(
                sel_drifts, stream, fdir / f"recovery_{stream}.pdf", force=force))

    print(f"[analyze] done: {len(written)} files written under {out}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Metrics, statistics, figures and tables.")
    parser.add_argument("--runs", type=Path, default=Path("results/runs"),
                        help="folder with one sub-folder per run (default: results/runs)")
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="outputs go to <out>/tables and <out>/figures (default: results)")
    parser.add_argument("--trigger", default="adwin",
                        help="trigger whose runs are compared between variants (default: adwin)")
    parser.add_argument("--control", default=stats.CONTROL,
                        help="variant the others are tested against (default: R0)")
    parser.add_argument("--W", type=int, default=m.W_DEFAULT, help="window length")
    parser.add_argument("--H", type=int, default=m.H_DEFAULT, help="horizon for the drop")
    parser.add_argument("--Hc", type=int, default=m.HC_DEFAULT, help="horizon after an alarm")
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    parser.add_argument("--skip-incomplete", action="store_true",
                        help="skip run folders without summary.json instead of failing")
    parser.add_argument("--maxrules", type=Path, nargs="+", default=(),
                        help="run folders with more rules, e.g. results/runs_warmup_maxrules10 "
                             "results/runs_warmup_maxrules20 ...; adds maxrules.tex")
    parser.add_argument("--timing", type=Path, default=None,
                        help="sequential timing runs (results/runs_warmup_timing): us/sample "
                             "for max_rules = 5 in maxrules.tex")
    args = parser.parse_args(argv)
    analyze(args.runs, args.out, args.trigger, args.control, args.W, args.H, args.Hc,
            args.force, args.skip_incomplete, args.maxrules, args.timing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
