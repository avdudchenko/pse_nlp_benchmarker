"""``pse-bench`` command line.

    pse-bench run   [--problems ...] [--solvers ...] [--tracks ...] [--steps ...] [--out DIR]
    pse-bench state build [--problems ...]
    pse-bench config validate [ids...]       # parse + schema + expression checks, no model
    pse-bench config check [ids...]          # ground-truth solve of every track and step
    pse-bench config scaffold <module> --id <package.name> [--run] [--out PATH]
    pse-bench plan [--problems ...] [--solvers ...]      # JSON for the CI job matrix
    pse-bench merge <shard dirs...> --out DIR [--expect-problems ...]
    pse-bench report <results dir> [--out site]
    pse-bench list
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

DEFAULT_CONFIG = "benchmarks.yaml"


def _split(values):
    if not values:
        return None
    if isinstance(values, str):  # a plain option ("a,b"), not an append list
        values = [values]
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


def _excluded(cfg: dict) -> list[dict]:
    """benchmarks.yaml `excluded:` as [{"problem", "reason"}] (mapping or list form)."""
    raw = cfg.get("excluded") or []
    if isinstance(raw, dict):
        return [{"problem": k, "reason": str(v)} for k, v in raw.items()]
    return [{"problem": str(x["problem"]), "reason": str(x.get("reason", ""))} for x in raw]


def _settings(args, problems=None, solvers=None):
    from pse_nlp_benchmarker.problems.config import STEP_SIZES, TRACKS
    from pse_nlp_benchmarker.runner import RunSettings

    cfg = load_benchmarks_yaml(args.config)
    d = cfg.get("defaults", {})
    problems = problems or _split(getattr(args, "problems", None)) or cfg.get("problems") or []
    solvers = solvers or _split(getattr(args, "solvers", None)) or cfg.get("solvers") or []
    if not problems or not solvers:
        raise SystemExit("No problems or solvers given (use --problems/--solvers or benchmarks.yaml)")
    time_limit = getattr(args, "time_limit", None)
    return RunSettings(
        problems=problems,
        solvers=solvers,
        tracks=_split(getattr(args, "tracks", None)) or cfg.get("tracks") or list(TRACKS),
        steps=_split(getattr(args, "steps", None)) or cfg.get("steps") or list(STEP_SIZES),
        time_limit_s=float(time_limit if time_limit is not None else d.get("time_limit_s", 900)),
        timeout_margin_s=float(d.get("timeout_margin_s", 300)),
        state_timeout_s=float(d.get("state_timeout_s", 3600)),
        residual_tol=float(d.get("residual_tol", 1e-6)),
        residual_abs_floor=float(d.get("residual_abs_floor", 1e-8)),
        residual_abs_tol=float(d.get("residual_abs_tol", 1e-10)),
        agreement_rtol=float(d.get("agreement_rtol", 1e-4)),
        rebuild_state=getattr(args, "rebuild_state", False),
        excluded=_excluded(cfg),
    )


def _out_dir(args, prefix=""):
    if getattr(args, "out", None):
        return Path(args.out)
    return Path("results") / "local" / (prefix + _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))


def cmd_run(args) -> int:
    from pse_nlp_benchmarker.runner import run_benchmark
    from pse_nlp_benchmarker.solvers import get_adapter

    settings = _settings(args)
    for s in settings.solvers:
        get_adapter(s)  # fail fast on unknown solver ids
    out = _out_dir(args)
    print(f"Running {len(settings.problems)} problem(s) x {len(settings.solvers)} solver(s) -> {out}")
    results = run_benchmark(settings, out, args.state_cache)
    cases = results["cases"]
    solved = sum(c["verified_solved"] for c in cases)
    scored = [c for c in cases if c.get("scored")]
    mism = sum(1 for c in cases if c.get("options_check") and not c["options_check"].get("ok", True))
    print(
        f"\n{solved}/{len(cases)} cases verified solved ({sum(c['verified_solved'] for c in scored)}/{len(scored)} scored); "
        f"{mism} with option mismatches. Results: {out / 'results.json'}"
    )
    return 0


def cmd_state_build(args) -> int:
    from pse_nlp_benchmarker.runner import RunSettings, ensure_state

    cfg = load_benchmarks_yaml(args.config)
    problems = _split(args.problems) or cfg.get("problems") or []
    d = cfg.get("defaults", {})
    settings = RunSettings(problems=problems, solvers=[], rebuild_state=True,
                           state_timeout_s=float(d.get("state_timeout_s", 3600)),
                           time_limit_s=float(d.get("time_limit_s", 900)))
    logs = Path("results") / "local" / "state-logs"
    rc = 0
    for p in problems:
        path, err = ensure_state(p, Path(args.state_cache), logs, settings, "initialized")
        print(f"{p} [initialized]: {'OK -> ' + str(path) if err is None else 'FAILED'}")
        if err is None:
            spath, err = ensure_state(p, Path(args.state_cache), logs, settings, "solved", path)
            print(f"{p} [solved]: {'OK -> ' + str(spath) if err is None else 'FAILED'}")
        if err:
            print(err)
            rc = 1
    return rc


def _config_ids(args):
    from pse_nlp_benchmarker.problems import list_problems

    return _split(args.ids) or list_problems()


def cmd_config_validate(args) -> int:
    from pse_nlp_benchmarker.problems import ConfigError, load_problem

    rc = 0
    for pid in _config_ids(args):
        try:
            cfg = load_problem(pid)
            print(f"OK   {pid}: {len(cfg.cases())} cases {cfg.cases()}")
        except ConfigError as err:
            print(f"FAIL {pid}: {err}")
            rc = 1
    return rc


def cmd_config_check(args) -> int:
    """Check every track and step of each config against the ground-truth rule.

    * Base cases (square/base, optimize/base) must be solved by the ground truth
      directly.
    * Step cases must be feasible in practice: solved directly, or reached by
      continuation. A step that only continuation reaches is a *hard* case, which is
      what the step track is for. A step that neither reaches is infeasible and fails
      the check.
    * Cold cases (build + setup only) must build into a square problem (DOF 0). Whether
      the ground truth then solves them is a result, not a config error: it is listed
      as COLD, and doesn't fail the check.
    """
    from pse_nlp_benchmarker.problems import load_problem
    from pse_nlp_benchmarker.runner import run_benchmark

    ids = _config_ids(args)
    args.rebuild_state = True  # configs under test may have changed their steps
    settings = _settings(args, problems=ids, solvers=[])
    settings.ground_truth_only = True
    settings.tracks, settings.steps = ["square", "optimize", "cold"], ["base", "small", "medium", "large"]
    out = _out_dir(args, prefix="config-check-")
    gts = sorted({load_problem(i).ground_truth for i in ids})
    print(f"config check: {len(ids)} problem(s), ground truth {', '.join(gts)} -> {out}")
    results = run_benchmark(settings, out, args.state_cache)
    cases = results["cases"]
    failed, hard, cold = [], [], []
    for c in cases:
        if c["track"] == "cold":
            if c["status"] in ("build_failed", "config_failed"):
                failed.append(c)
            elif not c["verified_solved"]:
                cold.append(c)
        elif c["step"] == "base":
            if not c["verified_solved"]:
                failed.append(c)
        elif not c["verified_solved"]:
            feas = c.get("feasibility") or {}
            (hard if feas.get("evidence") == "continuation" else failed).append(c)
    base_changed = [c for c in cases if ((c.get("case_info") or {}).get("step") or {}).get("base_mismatch")]
    print()
    for c in failed:
        first = (c.get("error") or c.get("termination_message") or "").strip().splitlines()
        what = ("cold start does not build into a square problem" if c["track"] == "cold"
                else "base case not solved by the ground truth" if c["step"] == "base"
                else "step target not reached by continuation either")
        print(f"FAIL {c['case_id']}: {what} ({c['status']}) {first[-1] if first else ''}")
    for c in hard:
        cont = c["feasibility"]["continuation"]
        print(f"HARD {c['case_id']}: ground truth fails directly ({c['status']}); feasible by continuation "
              f"({cont['solves']} solves, {cont['total_iterations']} iterations)")
    for c in cold:
        print(f"COLD {c['case_id']}: ground truth fails from a cold start ({c['status']}); not a config error")
    for c in base_changed:
        st = c["case_info"]["step"]
        print(f"WARN {c['case_id']}: step base value {st['base_value']:.6g} != config base {st['base_expected']}")
    n = len(cases)
    direct = sum(c["verified_solved"] for c in cases)
    print(f"\n{n - len(failed)}/{n} cases pass: {direct} solved directly by the ground truth, {len(hard)} hard "
          f"(continuation only), {len(cold)} cold starts the ground truth fails, {len(failed)} failing. Results: {out / 'results.json'}")
    return 1 if failed else 0


def cmd_config_scaffold(args) -> int:
    from pse_nlp_benchmarker.problems.config import config_root
    from pse_nlp_benchmarker.problems.scaffold import scaffold, write_scaffold

    cfg = scaffold(args.module, args.id, run=args.run)
    if args.stdout:
        print(json.dumps(cfg, indent=2, default=str))
        return 0
    package, name = args.id.split(".", 1)
    out = Path(args.out) if args.out else config_root() / package / f"{name}.json"
    print(f"wrote {write_scaffold(cfg, out)}")
    return 0


def cmd_plan(args) -> int:
    """Print the resolved run plan as JSON (used by the CI job matrix)."""
    s = _settings(args)
    print(json.dumps({"problems": s.problems, "solvers": s.solvers, "solvers_csv": ",".join(s.solvers),
                      "tracks": s.tracks, "steps": s.steps, "time_limit_s": s.time_limit_s}))
    return 0


def cmd_merge(args) -> int:
    from pse_nlp_benchmarker.merge import merge_shards

    merged = merge_shards(args.shards, args.out, expected_problems=_split(args.expect_problems), run_id=args.run_id)
    cases = merged["cases"]
    print(f"merged {len(args.shards)} shard dir(s): {len(cases)} cases, "
          f"{sum(c['verified_solved'] for c in cases)} verified solved -> {Path(args.out) / 'results.json'}"
          + ("" if merged["environment"]["consistent"] else "  (WARNING: shards ran different package versions)"))
    return 0


def cmd_changes(args) -> int:
    """Diff against the latest earlier run in --history. Exit code 0 = results changed
    (an issue should be opened), 3 = no change or nothing to compare with."""
    import json as _json
    from pathlib import Path

    from pse_nlp_benchmarker.versions import has_changes, issue_markdown, load_history, result_diff, run_month

    p = Path(args.results)
    new = _json.loads(((p / "results.json") if p.is_dir() else p).read_text(encoding="utf-8"))
    from pse_nlp_benchmarker.environment import run_os

    hist = load_history(args.history, before=run_month(new), os_id=run_os(new) or "linux")
    if not hist:
        print("changes: no earlier run in the history; nothing to compare")
        return 3
    month, old = hist[-1]
    d = result_diff(old, new)
    if args.json_out:
        Path(args.json_out).write_text(_json.dumps(d, indent=1, default=str), encoding="utf-8")
    md = issue_markdown(d, site_url=args.site_url)
    if args.markdown:
        Path(args.markdown).write_text(md, encoding="utf-8")
    s = d["summary"]
    print(f"changes vs {month}: {len(d['versions'])} version change(s); solved +{s['solved']} / lost {s['lost']}; "
          f"iterations {s['iterations']}; untagged {s['untagged']}")
    return 0 if has_changes(d) else 3


def cmd_report(args) -> int:
    from pse_nlp_benchmarker.report import build_site

    index = build_site(args.results, args.out, history=args.history)
    print(f"report written to {index.parent} (open {index})")
    return 0


def latest_runs(history: str | Path) -> dict:
    """``{os: (month, run directory)}``: each OS's latest run in a data-branch ``results/``.

    Reads ``YYYY-MM/<os>/results.json``, and pre-M11 months (``YYYY-MM/results.json``)
    as the OS they record. A later month replaces an earlier one per OS.
    """
    import json as _json

    from pse_nlp_benchmarker.environment import run_os

    root = Path(history)
    if (root / "results").is_dir() and not any(root.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]")):
        root = root / "results"
    found = {}
    for month_dir in sorted(root.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]")):
        subs = sorted(d for d in month_dir.iterdir() if d.is_dir() and (d / "results.json").is_file())
        if subs:
            for d in subs:
                found[d.name] = (month_dir.name, d)
        elif (month_dir / "results.json").is_file():
            res = _json.loads((month_dir / "results.json").read_text(encoding="utf-8"))
            found[run_os(res) or "linux"] = (month_dir.name, month_dir)
    return found


def cmd_latest(args) -> int:
    """Copy each OS's latest published run (results + extracted logs) to ``<out>/<os>/``
    and print the directories, space separated, for ``pse-bench report``."""
    import shutil
    import sys
    import tarfile

    exclude = set(_split(args.exclude) or [])
    out = Path(args.out)
    dirs = []
    for os_id, (month, src) in sorted(latest_runs(args.history).items()):
        if os_id in exclude:
            continue
        dst = out / os_id
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("results.json", "environment.json"):
            if (src / name).is_file():
                shutil.copyfile(src / name, dst / name)
        if (src / "logs.tar.gz").is_file():
            with tarfile.open(src / "logs.tar.gz") as tar:
                try:
                    tar.extractall(dst, filter="data")
                except TypeError:  # Python without extraction filters
                    tar.extractall(dst)
        print(f"latest {os_id}: {month} ({src})", file=sys.stderr)
        dirs.append(dst.as_posix())
    print(" ".join(dirs))
    return 0


def cmd_list(args) -> int:
    from pse_nlp_benchmarker.problems import list_problems, load_problem
    from pse_nlp_benchmarker.solvers import get_adapter, list_solvers

    print("Problems:")
    for pid in list_problems():
        cfg = load_problem(pid)
        print(f"  {pid:<28} {len(cfg.cases()):>2} cases  {cfg.description}")
    print("Solvers:")
    for sid in list_solvers():
        print(f"  {sid:<28} {get_adapter(sid).description}")
    return 0


def main(argv=None) -> int:
    from pse_nlp_benchmarker.state.cache import default_cache_dir

    parser = argparse.ArgumentParser(prog="pse-bench", description="PSE NLP solver benchmark")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="benchmarks YAML (default: %(default)s)")
    parser.add_argument("--state-cache", default=str(default_cache_dir()),
                        help="state cache dir (default: $PSE_BENCH_STATE_CACHE or %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run benchmark cases")
    p_run.add_argument("--problems", action="append", help="problem ids (comma separated, repeatable)")
    p_run.add_argument("--solvers", action="append", help="solver config ids (comma separated, repeatable)")
    p_run.add_argument("--tracks", action="append", help="square, optimize, cold")
    p_run.add_argument("--steps", action="append", help="base, small, medium, large")
    p_run.add_argument("--time-limit", type=float, help="solver time limit per case, seconds")
    p_run.add_argument("--out", help="output directory (default: results/local/<timestamp>)")
    p_run.add_argument("--rebuild-state", action="store_true", help="rebuild cached states first")
    p_run.set_defaults(func=cmd_run)

    p_state = sub.add_parser("state", help="state cache")
    state_sub = p_state.add_subparsers(dest="state_command", required=True)
    p_build = state_sub.add_parser("build", help="(re)build initialized and solved states")
    p_build.add_argument("--problems", action="append")
    p_build.set_defaults(func=cmd_state_build)

    p_cfg = sub.add_parser("config", help="problem configs")
    cfg_sub = p_cfg.add_subparsers(dest="config_command", required=True)
    p_val = cfg_sub.add_parser("validate", help="parse and check configs without building models")
    p_val.add_argument("ids", nargs="*", help="problem ids (default: all)")
    p_val.set_defaults(func=cmd_config_validate)
    p_chk = cfg_sub.add_parser("check", help="solve every track and step with the ground truth")
    p_chk.add_argument("ids", nargs="*", help="problem ids (default: all)")
    p_chk.add_argument("--time-limit", type=float)
    p_chk.add_argument("--out")
    p_chk.set_defaults(func=cmd_config_check)
    p_sc = cfg_sub.add_parser("scaffold", help="write a starting config for a flowsheet module")
    p_sc.add_argument("module", help="e.g. watertap.flowsheets.gac.gac")
    p_sc.add_argument("--id", required=True, help="problem id, e.g. watertap.gac")
    p_sc.add_argument("--run", action="store_true", help="build + initialize and list candidate decision variables")
    p_sc.add_argument("--out", help="output path (default: configs/<package>/<name>.json)")
    p_sc.add_argument("--stdout", action="store_true", help="print instead of writing a file")
    p_sc.set_defaults(func=cmd_config_scaffold)

    p_plan = sub.add_parser("plan", help="print the resolved problems/solvers as JSON (CI matrix)")
    p_plan.add_argument("--problems", action="append")
    p_plan.add_argument("--solvers", action="append")
    p_plan.set_defaults(func=cmd_plan)

    p_merge = sub.add_parser("merge", help="merge shard run directories into one run")
    p_merge.add_argument("shards", nargs="+", help="shard output directories (each with results.json)")
    p_merge.add_argument("--out", required=True)
    p_merge.add_argument("--expect-problems", action="append",
                         help="problems that should be present; missing ones are recorded as crash cases")
    p_merge.add_argument("--run-id")
    p_merge.set_defaults(func=cmd_merge)

    p_rep = sub.add_parser("report", help="build the static report site from one results directory per OS")
    p_rep.add_argument("results", nargs="+",
                       help="results directory (containing results.json) or results.json; one per OS (each gets <out>/<os>/)")
    p_rep.add_argument("--out", default="site", help="output directory (default: %(default)s)")
    p_rep.add_argument("--history", help="directory of earlier runs (YYYY-MM/<os>/results.json), e.g. the data branch's results/")
    p_rep.set_defaults(func=cmd_report)

    p_chg = sub.add_parser("changes", help="compare this run with the previous one; write the issue body")
    p_chg.add_argument("results", help="this run's results directory or results.json")
    p_chg.add_argument("--history", required=True,
                       help="directory of earlier runs (YYYY-MM/<os>/results.json); compared with the same OS only")
    p_chg.add_argument("--markdown", help="write the issue body (Markdown) here")
    p_chg.add_argument("--json", dest="json_out", help="write the full diff (JSON) here")
    p_chg.add_argument("--site-url", help="site URL to link from the issue")
    p_chg.set_defaults(func=cmd_changes)

    p_lat = sub.add_parser("latest", help="copy each OS's latest run from a data-branch results/ (for the site)")
    p_lat.add_argument("history", help="the data branch's results/ directory")
    p_lat.add_argument("--out", required=True, help="write <out>/<os>/ here")
    p_lat.add_argument("--exclude", help="OSes to skip, comma separated (e.g. the ones this run covered)")
    p_lat.set_defaults(func=cmd_latest)

    p_list = sub.add_parser("list", help="list problems and solvers")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
