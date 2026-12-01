"""Run the experiments described by a YAML config (WS-B).

    .\\.venv\\Scripts\\python.exe -m experiments.run_experiments --config experiments/configs/mve.yaml

Options: --dry-run (list the runs, run nothing), --jobs N (parallel processes),
--variants a,b (only these variants), --force (rewrite existing runs), --out DIR.

The run_id does not contain n, the scaling or the parameters, so two configs that share
a stream/seed/variant/trigger (e.g. smoke and mve, or max_rules 5 and 20) must write to
different output folders; the runner refuses to skip an existing run whose settings
differ. Each config names its own folder with the optional key "out"; --out overrides it.

Optional config key:
  out                         output folder, relative to the repo root (default results/runs)

Config keys (all required, unknown keys are rejected):
  name                        label stored in every config.json
  scaling                     "global" or "warmup"
  n                           default stream length
  seeds                       list of stream seeds
  streams                     list of stream names, or {name: ..., n: ...} to override n
  arms                        list of {variants: [...], triggers: [...], streams: [...]?};
                              every variant x trigger of an arm is run on every stream
                              (or only on the arm's own "streams" list, if given)
  measure_memory              true = second pass with tracemalloc to get peak_mem_kb
  random_trigger_seed_offset  seed of the random trigger = stream seed + this offset
  stream_params               {stream name: {...}}   (optional entries)
  trigger_params              {trigger name: {...}}  (optional entries)
  model_params                {variant: {...}}       (one entry per variant used)
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from src.contracts import VARIANTS
from src.utils.prequential import (
    REPO_ROOT,
    _check_same_settings,
    collect_provenance,
    make_run_id,
    run_one_safe,
    update_index,
)
from src.utils.streams import SCALINGS, STREAM_NAMES
from src.utils.triggers import TRIGGER_NAMES

CONFIG_KEYS = [
    "name", "scaling", "n", "seeds", "streams", "arms", "measure_memory",
    "random_trigger_seed_offset", "stream_params", "trigger_params", "model_params",
]
OPTIONAL_CONFIG_KEYS = {"out": "results/runs"}


def load_config(path: Path) -> dict:
    """Read and validate a config file. Any missing or unknown key is an error."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: the config must be a mapping")
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    unknown = sorted(set(cfg) - set(CONFIG_KEYS) - set(OPTIONAL_CONFIG_KEYS))
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {missing}, unknown keys {unknown}")
    if cfg["scaling"] not in SCALINGS:
        raise ValueError(f"{path}: scaling must be one of {SCALINGS}, got {cfg['scaling']!r}")
    if not cfg["seeds"] or not cfg["streams"] or not cfg["arms"]:
        raise ValueError(f"{path}: seeds, streams and arms must not be empty")
    for key in ["stream_params", "trigger_params", "model_params"]:
        cfg[key] = cfg[key] or {}
    for key, default in OPTIONAL_CONFIG_KEYS.items():
        cfg.setdefault(key, default)
    if not isinstance(cfg["out"], str) or not cfg["out"].strip():
        raise ValueError(f"{path}: out must be a folder path, got {cfg['out']!r}")
    return cfg


def expand_runs(cfg: dict, only_variants: list[str] | None = None) -> list[dict]:
    """Turn a config into the list of run specs (without output folder and provenance).

    Order: stream, seed, then arms as written. Runs with the "random" trigger are moved to
    the end, because each one needs the finished R0/adwin run of its stream and seed.
    """
    streams = []
    for entry in cfg["streams"]:
        entry = {"name": entry} if isinstance(entry, str) else dict(entry)
        if set(entry) - {"name", "n"} or "name" not in entry:
            raise ValueError(f"Bad stream entry {entry!r}; use a name or {{name, n}}")
        if entry["name"] not in STREAM_NAMES:
            raise ValueError(f"Unknown stream {entry['name']!r}; expected one of {STREAM_NAMES}")
        streams.append((entry["name"], int(entry.get("n", cfg["n"]))))

    known = {name for name, _ in streams}
    specs, seen = [], set()
    for stream, n in streams:
        for seed in cfg["seeds"]:
            for arm in cfg["arms"]:
                if set(arm) - {"variants", "triggers", "streams"} or not (
                    "variants" in arm and "triggers" in arm
                ):
                    raise ValueError(f"Bad arm {arm!r}; needs variants and triggers")
                arm_streams = arm.get("streams")
                if arm_streams is not None:
                    bad = sorted(set(arm_streams) - known)
                    if bad:
                        raise ValueError(f"Arm refers to streams not in the config: {bad}")
                    if stream not in arm_streams:
                        continue
                for variant in arm["variants"]:
                    if variant not in VARIANTS:
                        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
                    if only_variants is not None and variant not in only_variants:
                        continue
                    if variant not in cfg["model_params"]:
                        raise ValueError(f"model_params has no entry for variant {variant!r}")
                    for trigger in arm["triggers"]:
                        if trigger not in TRIGGER_NAMES:
                            raise ValueError(
                                f"Unknown trigger {trigger!r}; expected one of {TRIGGER_NAMES}"
                            )
                        run_id = make_run_id(stream, seed, variant, trigger)
                        if run_id in seen:
                            raise ValueError(f"The config produces run {run_id!r} twice")
                        seen.add(run_id)
                        specs.append(
                            {
                                "config_name": cfg["name"],
                                "stream": stream,
                                "seed": int(seed),
                                "n": n,
                                "scaling": cfg["scaling"],
                                "variant": variant,
                                "trigger": trigger,
                                "stream_params": dict(cfg["stream_params"].get(stream) or {}),
                                "model_params": dict(cfg["model_params"][variant] or {}),
                                "trigger_params": dict(cfg["trigger_params"].get(trigger) or {}),
                                "measure_memory": bool(cfg["measure_memory"]),
                                "random_seed": int(seed) + int(cfg["random_trigger_seed_offset"]),
                            }
                        )
    # Stable sort: everything that is not "random" first, original order kept inside each group.
    return sorted(specs, key=lambda s: s["trigger"] == "random")


def _run_batch(specs: list[dict], jobs: int, done_so_far: int, total: int) -> list[dict]:
    """Run a list of specs, sequentially or in ``jobs`` processes, printing progress."""
    results = []

    def report(res: dict) -> None:
        k = done_so_far + len(results)
        if res["status"] == "done":
            extra = f"acc={res['final_acc']:.4f} alarms={res['n_alarms']} {res['runtime_s']:.1f}s"
        elif res["status"] == "skipped":
            extra = "already exists (use --force to rewrite)"
        else:
            extra = res["error"]
        print(f"[{k}/{total}] {res['status']:<7} {res['run_id']}  {extra}", flush=True)

    if jobs <= 1:
        for spec in specs:
            results.append(run_one_safe(spec))
            report(results[-1])
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(run_one_safe, spec) for spec in specs]
            for fut in as_completed(futures):
                results.append(fut.result())
                report(results[-1])
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="YAML file in experiments/configs/")
    parser.add_argument(
        "--out", default=None,
        help="output folder; overrides the config's 'out' (default: results/runs)",
    )
    parser.add_argument("--jobs", type=int, default=1, help="number of parallel processes")
    parser.add_argument("--variants", default=None, help="comma-separated subset of variants to run")
    parser.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    parser.add_argument("--force", action="store_true", help="rewrite runs that already exist")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")

    only = None
    if args.variants is not None:
        only = [v.strip() for v in args.variants.split(",") if v.strip()]
        bad = sorted(set(only) - set(VARIANTS))
        if bad or not only:
            parser.error(f"--variants: unknown variant(s) {bad}; expected some of {VARIANTS}")

    cfg = load_config(Path(args.config))
    out_root = Path(args.out if args.out is not None else cfg["out"])
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root  # relative paths are relative to the repo root
    specs = expand_runs(cfg, only)
    if not specs:
        print("No runs selected.")
        return 1

    if args.dry_run:
        for spec in specs:
            run_id = make_run_id(spec["stream"], spec["seed"], spec["variant"], spec["trigger"])
            run_dir = out_root / run_id
            if not run_dir.exists():
                state = "to run"
            else:
                # An existing folder counts as "done" only if it was made with the same
                # settings; otherwise the real run would stop with an error, so say so now.
                try:
                    _check_same_settings(run_dir, spec, run_id)
                    state = "exists"
                except (ValueError, FileNotFoundError):
                    state = "exists with OTHER settings: would fail, use another --out"
            print(f"{run_id}  n={spec['n']}  [{state}]")
        print(f"{len(specs)} runs (dry run, nothing executed). Output folder: {out_root}")
        return 0

    provenance = collect_provenance()
    if provenance["git_dirty"]:
        print("WARNING: there are uncommitted changes; config.json will record git_dirty=true.")
    for spec in specs:
        spec.update(out_root=str(out_root), force=args.force, provenance=provenance)

    print(f"Config {cfg['name']}: {len(specs)} runs, jobs={args.jobs}, output {out_root}", flush=True)
    start = time.perf_counter()
    # Two phases: the "random" runs read the number of ADWIN alarms from the finished
    # R0/adwin runs, so they must start only after all the others are done.
    first = [s for s in specs if s["trigger"] != "random"]
    second = [s for s in specs if s["trigger"] == "random"]
    results = _run_batch(first, args.jobs, 0, len(specs))
    results += _run_batch(second, args.jobs, len(results), len(specs))

    # The index sits next to the output folder and is named after it:
    # results/runs -> results/runs_index.csv (the contract), results/smoke_runs ->
    # results/smoke_runs_index.csv, so separate output folders never share an index.
    index_path = out_root.parent / f"{out_root.name}_index.csv"
    n_index = update_index(index_path, out_root, specs)
    counts = {s: sum(r["status"] == s for r in results) for s in ["done", "skipped", "failed"]}
    print(
        f"Finished in {time.perf_counter() - start:.1f}s: {counts['done']} done, "
        f"{counts['skipped']} skipped, {counts['failed']} failed. Index: {n_index} runs."
    )
    failed = [r for r in results if r["status"] == "failed"]
    for r in failed:
        print(f"\n--- FAILED {r['run_id']} ---\n{r['traceback']}", file=sys.stderr)
    return 1 if failed else 0


# On Windows, worker processes re-import this module; without this guard each worker
# would start the whole experiment again.
if __name__ == "__main__":
    sys.exit(main())
