"""``pse-bench`` command line.

    pse-bench run   [--config benchmarks.yaml] [--problems ...] [--solvers ...] [--out DIR]
    pse-bench state build [--problems ...]
    pse-bench list
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from pathlib import Path

DEFAULT_CONFIG = "benchmarks.yaml"


def _split(values):
    if not values:
        return None
    out = []
    for v in values:
        out.extend(x.strip() for x in v.split(",") if x.strip())
    return out


def load_benchmarks_yaml(path: str | Path) -> dict:
    import yaml

    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if data.get("schema_version", 1) != 1:
        raise SystemExit(f"{p}: unsupported schema_version {data.get('schema_version')}")
    return data


def _settings(args):
    from pse_nlp_benchmarker.runner import RunSettings

    cfg = load_benchmarks_yaml(args.config)
    d = cfg.get("defaults", {})
    problems = _split(args.problems) or cfg.get("problems") or []
    solvers = _split(args.solvers) or cfg.get("solvers") or []
    if not problems or not solvers:
        raise SystemExit("No problems or solvers given (use --problems/--solvers or benchmarks.yaml)")
    return RunSettings(
        problems=problems,
        solvers=solvers,
        tracks=_split(args.tracks) or cfg.get("tracks") or ["square"],
        time_limit_s=float(args.time_limit if args.time_limit is not None else d.get("time_limit_s", 900)),
        timeout_margin_s=float(d.get("timeout_margin_s", 300)),
        state_timeout_s=float(d.get("state_timeout_s", 3600)),
        residual_tol=float(d.get("residual_tol", 1e-6)),
        rebuild_state=getattr(args, "rebuild_state", False),
    )


def cmd_run(args) -> int:
    from pse_nlp_benchmarker.runner import run_benchmark
    from pse_nlp_benchmarker.solvers import get_adapter

    settings = _settings(args)
    for s in settings.solvers:
        get_adapter(s)  # fail fast on unknown solver ids
    out = Path(args.out) if args.out else Path("results") / "local" / _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"Running {len(settings.problems)} problem(s) x {len(settings.solvers)} solver(s) -> {out}")
    results = run_benchmark(settings, out, args.state_cache)
    n = len(results["cases"])
    solved = sum(c["verified_solved"] for c in results["cases"])
    mism = sum(1 for c in results["cases"] if c.get("options_check") and not c["options_check"].get("ok", True))
    print(f"\n{solved}/{n} cases verified solved; {mism} with option mismatches. Results: {out / 'results.json'}")
    return 0


def cmd_state_build(args) -> int:
    from pse_nlp_benchmarker.runner import RunSettings, ensure_state

    cfg = load_benchmarks_yaml(args.config)
    problems = _split(args.problems) or cfg.get("problems") or []
    settings = RunSettings(problems=problems, solvers=[], rebuild_state=True,
                           state_timeout_s=float(cfg.get("defaults", {}).get("state_timeout_s", 3600)))
    logs = Path("results") / "local" / "state-logs"
    rc = 0
    for p in problems:
        path, err = ensure_state(p, Path(args.state_cache), logs, settings)
        print(f"{p}: {'OK -> ' + str(path) if err is None else 'FAILED'}")
        if err:
            print(err)
            rc = 1
    return rc


def cmd_list(args) -> int:
    from pse_nlp_benchmarker.problems import list_problems, load_problem
    from pse_nlp_benchmarker.solvers import get_adapter, list_solvers

    print("Problems:")
    for pid in list_problems():
        print(f"  {pid:<28} {load_problem(pid).description}")
    print("Solvers:")
    for sid in list_solvers():
        print(f"  {sid:<28} {get_adapter(sid).description}")
    return 0


def main(argv=None) -> int:
    from pse_nlp_benchmarker.state.cache import DEFAULT_CACHE_DIR

    parser = argparse.ArgumentParser(prog="pse-bench", description="PSE NLP solver benchmark")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="benchmarks YAML (default: %(default)s)")
    parser.add_argument("--state-cache", default=DEFAULT_CACHE_DIR, help="state cache dir (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run benchmark cases")
    p_run.add_argument("--problems", action="append", help="problem ids (comma separated, repeatable)")
    p_run.add_argument("--solvers", action="append", help="solver config ids (comma separated, repeatable)")
    p_run.add_argument("--tracks", action="append", help="tracks (M1: square)")
    p_run.add_argument("--time-limit", type=float, help="solver time limit per case, seconds")
    p_run.add_argument("--out", help="output directory (default: results/local/<timestamp>)")
    p_run.add_argument("--rebuild-state", action="store_true", help="rebuild initialized states first")
    p_run.set_defaults(func=cmd_run)

    p_state = sub.add_parser("state", help="initialized-state cache")
    state_sub = p_state.add_subparsers(dest="state_command", required=True)
    p_build = state_sub.add_parser("build", help="(re)build initialized states")
    p_build.add_argument("--problems", action="append")
    p_build.set_defaults(func=cmd_state_build)

    p_list = sub.add_parser("list", help="list problems and solvers")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
