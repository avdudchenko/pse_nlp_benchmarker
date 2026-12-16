"""``pse-bench`` command line.

    pse-bench run   [--problems ...] [--solvers ...] [--tracks ...] [--steps ...] [--out DIR]
    pse-bench state build [--problems ...]
    pse-bench config validate [ids...]       # parse + schema + expression checks, no model
    pse-bench config check [ids...]          # ground-truth solve of every track and step
    pse-bench config scaffold <module> --id <package.name> [--run] [--out PATH]
    pse-bench plan [--problems ...] [--solvers ...]      # JSON for the CI job matrix
    pse-bench merge <shard dirs...> --out DIR [--expect-problems ...]
    pse-bench report <results dir> [--out site] [--sweeps DIR]
    pse-bench list
    pse-bench sweep list                                  # option sweeps and their variants
    pse-bench sweep plan <sweep> --stage screen|confirm [--variants ...] [--from-screen DIR]
    pse-bench sweep run <sweep> --stage screen|confirm [--variants ...] [--from-screen DIR] [--out DIR]
    pse-bench sweep preflight [sweep ...]                 # every variant on the toy problem
    pse-bench sweep screen-set <run dirs...>              # Phase 0: screening sets from past runs
    pse-bench sweep rank <run dirs...>                    # rank variants; promotion rule per OS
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
        time_limit_s=float(time_limit if time_limit is not None else d.get("time_limit_s", 600)),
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
                           time_limit_s=float(d.get("time_limit_s", 600)))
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

    index = build_site(args.results, args.out, history=args.history, sweeps=args.sweeps)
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


# ------------------------------------------------------------------------------ sweeps
def _sweep_plan(args) -> dict:
    """Resolve a sweep stage into problems, solvers and tracks (``sweep plan`` / ``sweep run``)."""
    from pse_nlp_benchmarker.sweeps import get_sweep
    from pse_nlp_benchmarker.sweeps.analysis import rank, select_top

    sweep = get_sweep(args.sweep)
    cfg = load_benchmarks_yaml(args.config)
    problems = _split(getattr(args, "problems", None))
    if not problems:
        problems = list(sweep.screen) if args.stage == "screen" and sweep.screen else list(cfg.get("problems") or [])
    tags = _split(getattr(args, "variants", None))
    ids = _split(getattr(args, "ids", None))
    if ids:
        allowed = set(sweep.variant_ids())
        bad = [i for i in ids if i not in allowed]
        if bad:
            raise SystemExit(f"--ids: not variant configs of sweep {sweep.id}: {bad}")
        variants = ids
    elif tags:
        variants = sweep.variant_ids(tags)
    elif args.stage == "confirm":
        if not getattr(args, "from_screen", None):
            raise SystemExit("confirm stage: give --variants, or --from-screen <screen results dir> to take the best")
        cases = []
        for d in _split(args.from_screen):
            p = Path(d)
            cases += json.loads(((p / "results.json") if p.is_dir() else p).read_text(encoding="utf-8"))["cases"]
        top = args.top if getattr(args, "top", None) else sweep.confirm_top
        ran = {c["solver"] for c in cases}
        variants = select_top(rank(cases, [v for v in sweep.variant_ids() if v in ran]), top)
        if not variants:
            raise SystemExit(f"confirm stage: no variant of {sweep.id} gained cases in the screen results")
    else:
        variants = sweep.variant_ids()
    from pse_nlp_benchmarker.sweeps import split_id

    bases = [b for b in sweep.base if any(split_id(v)[0] == b for v in variants)]
    solvers = bases + variants
    return {"sweep": sweep.id, "stage": args.stage, "problems": problems, "solvers": solvers,
            "solvers_csv": ",".join(solvers), "variants": variants, "variants_csv": ",".join(variants),
            "tracks": list(sweep.tracks), "tracks_csv": ",".join(sweep.tracks)}


RUNNERS = {"linux": "ubuntu-24.04", "macos": "macos-26", "windows": "windows-2022"}
MAX_MATRIX_JOBS = 256   # GitHub Actions' limit on jobs in one matrix


def sweep_matrix(sweeps: str, stage: str, variants: str | None = None, problems: str | None = None,
                 oses: str | None = None, screen_root: str | None = None, config: str | None = None,
                 top: int | None = None) -> dict:
    """The CI matrix for one or more sweeps run together.

    ``sweeps`` is "all" or comma-separated ids. ``variants`` (tags or base+tag ids) go to
    the sweeps that define them; a sweep with none of them is skipped. A confirm stage
    without variants takes the best from ``<screen_root>/<sweep>/screen/linux``, and
    skips (with a note) a sweep that has no stored screen run or no variant that gained.
    Returns ``{"jobs": [{sweep, problem, os, runner, variants}], "merges": [{sweep, os,
    problems}], "sweeps": [...], "notes": [...]}``.
    """
    from types import SimpleNamespace

    from pse_nlp_benchmarker.sweeps import load_sweeps, split_id

    known = load_sweeps()
    ids = list(known) if sweeps.strip() in ("", "all") else _split(sweeps)
    bad = [i for i in ids if i not in known]
    if bad:
        raise SystemExit(f"unknown sweep(s) {bad}; known: {', '.join(known)}")
    os_ids = list(dict.fromkeys(_split(oses) or (["linux", "macos", "windows"] if stage == "confirm" else ["linux"])))
    bad = [o for o in os_ids if o not in RUNNERS]
    if bad:
        raise SystemExit(f"unknown OS {bad} (choose from {', '.join(RUNNERS)})")
    wanted = _split(variants)
    jobs, merges, used, notes = [], [], [], []
    for sid in ids:
        sweep = known[sid]
        args = SimpleNamespace(sweep=sid, stage=stage, config=config or DEFAULT_CONFIG, problems=problems, variants=None,
                               ids=None, from_screen=None, top=top)
        if wanted:
            mine_ids = [w for w in wanted if "+" in w and split_id(w)[1] in sweep.variants]
            mine_tags = [w for w in wanted if "+" not in w and w in sweep.variants]
            if not mine_ids and not mine_tags:
                continue
            args.ids, args.variants = mine_ids or None, mine_tags or None
            if mine_ids and mine_tags:
                args.ids = mine_ids + sweep.variant_ids(mine_tags)
                args.variants = None
        elif stage == "confirm":
            d = Path(screen_root or ".") / sid / "screen" / "linux"
            if not (d / "results.json").is_file():
                notes.append(f"{sid}: skipped, no stored screen run ({d})")
                continue
            args.from_screen = str(d)
        try:
            plan = _sweep_plan(args)
        except SystemExit as err:
            if len(ids) == 1:
                raise
            notes.append(f"{sid}: skipped, {err}")
            continue
        used.append(sid)
        for o in os_ids:
            merges.append({"sweep": sid, "os": o, "problems": ",".join(plan["problems"])})
            for prob in plan["problems"]:
                jobs.append({"sweep": sid, "problem": prob, "os": o, "runner": RUNNERS[o],
                             "variants": plan["variants_csv"]})
    if wanted:
        unknown = [w for w in wanted if not any(
            (split_id(w)[1] if "+" in w else w) in known[s].variants for s in ids)]
        if unknown:
            raise SystemExit(f"variants not in the selected sweeps: {unknown}")
    if not jobs:
        raise SystemExit("nothing to run" + (": " + "; ".join(notes) if notes else ""))
    if len(jobs) > MAX_MATRIX_JOBS:
        per = {s: sum(j["sweep"] == s for j in jobs) for s in used}
        raise SystemExit(f"{len(jobs)} jobs exceed the {MAX_MATRIX_JOBS}-job matrix limit ({per}); "
                         "run fewer sweeps, OSes or problems at once")
    return {"jobs": jobs, "merges": merges, "sweeps": used, "notes": notes}


def cmd_sweep_matrix(args) -> int:
    m = sweep_matrix(args.sweeps, args.stage, args.variants, args.problems, args.os, args.screen_root,
                     args.config, args.top)
    for n in m["notes"]:
        print(n, file=sys.stderr)
    print(json.dumps(m))
    return 0


def cmd_sweep_list(args) -> int:
    from pse_nlp_benchmarker.sweeps import load_sweeps

    for s in load_sweeps().values():
        print(f"{s.id}: {s.title} (bases {', '.join(s.base)}; tracks {', '.join(s.tracks)}; "
              f"screen {len(s.screen) or 'all'} problems; {len(s.variant_ids())} variant configs)")
        for v in s.variants.values():
            only = f" [only {', '.join(v.only)}]" if v.only else ""
            print(f"  {v.tag:<26} {', '.join(f'{k}={x}' for k, x in v.options.items())}{only}")
    return 0


def cmd_sweep_plan(args) -> int:
    print(json.dumps(_sweep_plan(args)))
    return 0


def cmd_sweep_run(args) -> int:
    from pse_nlp_benchmarker.runner import run_benchmark
    from pse_nlp_benchmarker.solvers import get_adapter

    plan = _sweep_plan(args)
    settings = _settings(args, problems=plan["problems"], solvers=plan["solvers"])
    settings.tracks = _split(getattr(args, "tracks", None)) or plan["tracks"]
    settings.with_ground_truth = True
    settings.sweep = {"id": plan["sweep"], "stage": plan["stage"], "variants": plan["variants"]}
    for s in settings.solvers:
        get_adapter(s)
    out = _out_dir(args, prefix=f"sweep-{plan['sweep']}-{plan['stage']}-")
    print(f"sweep {plan['sweep']} ({plan['stage']}): {len(settings.problems)} problem(s) x "
          f"{len(settings.solvers)} config(s) + ground truths -> {out}")
    results = run_benchmark(settings, out, args.state_cache)
    return _print_rank(results["cases"], label=str(out))


def _print_rank(cases, label="") -> int:
    from pse_nlp_benchmarker.sweeps.analysis import rank

    effects = rank(cases)
    print(f"\n{label}\n{'variant':<48} {'gain':>4} {'lost':>4} {'both':>4} {'it.ratio':>8} {'cold +/-':>8} "
          f"{'disagr':>6} {'moved b->v':>10}  rule")
    for e in effects:
        i, c = e["initialized"], e["cold"]
        ratio = "-" if i["geomean_iteration_ratio"] is None else f"{i['geomean_iteration_ratio']:.2f}"
        print(f"{e['variant']:<48} {i['gained']:>4} {i['lost']:>4} {i['both']:>4} {ratio:>8} "
              f"{'+' + str(c['gained']) + '/-' + str(c['lost']):>8} {i['new_disagreements'] + c['new_disagreements']:>6} "
              f"{str(i['push_moved_base']) + '->' + str(i['push_moved_variant']):>10}  {'pass' if e['passes_rule'] else '-'}")
    return 0


def cmd_sweep_preflight(args) -> int:
    """Solve the toy problem with every variant: catches option names or values the
    solver rejects before a sweep spends CI time on them.

    FAIL (exit 1): the solver rejected the options (solver error or crash) or the options
    it reports differ from the expected ones. WARN: the solve ran with the right options
    but didn't reach a verified solution. That is a result the sweep should measure, not a
    configuration error."""
    import tempfile

    from pse_nlp_benchmarker.runner import run_benchmark
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.sweeps import load_sweeps

    sweeps = _split(args.sweeps) or list(load_sweeps())
    variants = [v for s in sweeps for v in load_sweeps()[s].variant_ids()]
    unavailable = sorted({v for v in variants if not get_adapter(v).available()})
    variants = [v for v in variants if v not in unavailable]
    settings = _settings(args, problems=["test.toy"], solvers=variants)
    settings.tracks, settings.steps, settings.continuation = ["square"], ["base"], False
    settings.with_ground_truth = True
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="sweep-preflight-"))
    print(f"preflight: {len(variants)} variant config(s) on test.toy -> {out}")
    results = run_benchmark(settings, out, args.state_cache, log=lambda *_: None)
    bad, warn = [], []
    for c in results["cases"]:
        if c["solver"] not in variants:
            continue
        chk = c.get("options_check") or {}
        why = c.get("termination_message") or c.get("status")
        if c["status"] in ("solver_error", "crash") or not chk.get("ok", True):
            mism = "; ".join(chk.get("mismatches", []))
            bad.append(f"FAIL {c['solver']}: {why}{' | ' + mism if mism else ''}")
        elif not c["verified_solved"]:
            res = (c.get("verification") or {}).get("max_residual")
            warn.append(f"WARN {c['solver']}: {why}, not verified (max residual {res})")
    for v in unavailable:
        print(f"SKIP {v}: solver not installed here")
    for line in bad + warn:
        print(line)
    print(f"{len(variants) - len(bad)}/{len(variants)} variant configs run with the expected options; "
          f"{len(warn)} of them did not reach a verified solution on the toy problem")
    return 1 if bad else 0


def cmd_sweep_screen_set(args) -> int:
    from pse_nlp_benchmarker.sweeps.screening import screen_candidates, summary_lines

    solvers = _split(args.solvers) or ["ipopt_v2_presolve", "pounce_v2_presolve"]
    cand = screen_candidates(args.runs, solvers, costly_iterations=args.costly_iterations)
    print("\n".join(summary_lines(cand)))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(cand, indent=1, default=str), encoding="utf-8")
    return 0


def cmd_sweep_rank(args) -> int:
    """Rank the variants in one run per OS; the promotion verdict across them."""
    from pse_nlp_benchmarker.environment import run_os
    from pse_nlp_benchmarker.migrate import migrate_results
    from pse_nlp_benchmarker.sweeps.analysis import rank, select_top, verdict

    by_os: dict[str, list] = {}
    for d in args.runs:
        p = Path(d)
        res = migrate_results(json.loads(((p / "results.json") if p.is_dir() else p).read_text(encoding="utf-8")))
        os_id = run_os(res) or "linux"
        by_os[os_id] = rank(res["cases"])
        _print_rank(res["cases"], label=f"{os_id}: {p}")
    variants = list(dict.fromkeys(e["variant"] for effs in by_os.values() for e in effs))
    verdicts = {v: verdict({o: e for o, effs in by_os.items() for e in effs if e["variant"] == v}) for v in variants}
    print("\nPromotion verdict (rule on every OS run):")
    for v in variants:
        print(f"  {v:<48} {verdicts[v]}")
    first = next(iter(by_os.values()), [])
    top = select_top(first, args.top) if args.top else []
    if top:
        print(f"\nBest {args.top} per base (first run): {','.join(top)}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"by_os": by_os, "verdicts": verdicts, "top": top}, indent=1,
                                                  default=str), encoding="utf-8")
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
    p_rep.add_argument("--sweeps", help="directory of sweep runs (<sweep>/<stage>/<os>/results.json), e.g. the data "
                                        "branch's results/sweeps/, for the Options page")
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

    p_sw = sub.add_parser("sweep", help="solver-option sweeps (variants base+tag, see sweeps/*.yaml)")
    sw_sub = p_sw.add_subparsers(dest="sweep_command", required=True)
    p_swl = sw_sub.add_parser("list", help="list the sweeps and their variants")
    p_swl.set_defaults(func=cmd_sweep_list)
    for name, func, hlp in (("plan", cmd_sweep_plan, "print a sweep stage's problems and solvers as JSON (CI)"),
                            ("run", cmd_sweep_run, "run a sweep stage (with each problem's ground truth)")):
        p = sw_sub.add_parser(name, help=hlp)
        p.add_argument("sweep", help="sweep id (pse-bench sweep list)")
        p.add_argument("--stage", choices=["screen", "confirm"], default="screen")
        p.add_argument("--variants", action="append", help="variant tags (default: all; confirm: or --from-screen)")
        p.add_argument("--ids", action="append", help="exact variant configs (base+tag), instead of --variants")
        p.add_argument("--from-screen", help="confirm: screen results dir(s); takes the best --top per base")
        p.add_argument("--top", type=int, help="confirm with --from-screen: variants per base (default: the sweep's confirm_top)")
        p.add_argument("--problems", action="append", help="default: the sweep's screen set (screen) or benchmarks.yaml (confirm)")
        if name == "run":
            p.add_argument("--tracks", action="append", help="default: the sweep's tracks")
            p.add_argument("--steps", action="append")
            p.add_argument("--time-limit", type=float)
            p.add_argument("--out")
        p.set_defaults(func=func)
    p_swm = sw_sub.add_parser("matrix", help="CI job matrix for one or more sweeps run together (JSON)")
    p_swm.add_argument("sweeps", help='"all" or comma-separated sweep ids')
    p_swm.add_argument("--stage", choices=["screen", "confirm"], default="screen")
    p_swm.add_argument("--variants", help="tags or base+tag ids, comma separated (each goes to its sweep)")
    p_swm.add_argument("--problems", help="default: each sweep's screen set (screen) or benchmarks.yaml (confirm)")
    p_swm.add_argument("--os", help="default: linux (screen), linux,macos,windows (confirm)")
    p_swm.add_argument("--screen-root", help="confirm without variants: dir with <sweep>/screen/linux/results.json")
    p_swm.add_argument("--top", type=int, help="confirm from the screen run: variants per base")
    p_swm.set_defaults(func=cmd_sweep_matrix)
    p_swp = sw_sub.add_parser("preflight", help="solve the toy problem with every variant (catches bad options)")
    p_swp.add_argument("sweeps", nargs="*", help="sweep ids (default: all)")
    p_swp.add_argument("--out")
    p_swp.set_defaults(func=cmd_sweep_preflight)
    p_sws = sw_sub.add_parser("screen-set", help="Phase 0: screening sets from past runs (logs extracted)")
    p_sws.add_argument("runs", nargs="+", help="run directories (results.json + logs), one per OS")
    p_sws.add_argument("--solvers", help="base configs (default: ipopt_v2_presolve,pounce_v2_presolve)")
    p_sws.add_argument("--costly-iterations", type=int, default=100,
                       help="median iterations on moved starts that count as costly (default: %(default)s)")
    p_sws.add_argument("--json", dest="json_out")
    p_sws.set_defaults(func=cmd_sweep_screen_set)
    p_swr = sw_sub.add_parser("rank", help="rank the variants in sweep runs (one per OS); promotion verdict")
    p_swr.add_argument("runs", nargs="+", help="sweep results directories, one per OS")
    p_swr.add_argument("--top", type=int, help="also print the best N variants per base")
    p_swr.add_argument("--json", dest="json_out")
    p_swr.set_defaults(func=cmd_sweep_rank)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
