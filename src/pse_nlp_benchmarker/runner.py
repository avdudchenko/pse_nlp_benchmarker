"""Run benchmark cases, each in its own subprocess, and merge the results.

For each problem the runner:

1. ensures the initialized state exists, plus the solved state when any optimize or
   step case is requested, building each in its own subprocess if needed;
2. runs every (track, step) case for every solver in a worker subprocess with a hard
   timeout, so a crash or hang only loses that one case. In each (problem, track,
   step) group the ground truth (``ipopt-watertap``) runs first;
3. scores each group against the ground truth:

   - if the ground truth did not reach a verified solution, the case doesn't count
     against the other solvers (``scored=false``);
   - each solver's ``key_outputs`` are compared with the ground truth's to flag a
     different local solution (``agreement``);
   - ``cold`` cases (the square problem from build + setup only) take
     their feasibility evidence and reference solution from the square/base ground
     truth, which already solved the same problem from the initialized point;
4. merges the cases into ``<out_dir>/results.json`` and validates it against the
   results schema.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from pse_nlp_benchmarker.environment import capture_environment
from pse_nlp_benchmarker.problems.config import COLD, STEP_SIZES, TRACKS, load_problem
from pse_nlp_benchmarker.state.cache import GROUND_TRUTH, state_path
from pse_nlp_benchmarker.state.model_state import ModelState, StateMismatchError
from pse_nlp_benchmarker.worker import RESULT_FILE, base_result

RESULTS_SCHEMA_VERSION = 1  # frozen at v1.0; bump only with a step in migrate.py


@dataclass
class RunSettings:
    problems: list[str]
    solvers: list[str]
    tracks: list[str] = field(default_factory=lambda: list(TRACKS))
    steps: list[str] = field(default_factory=lambda: list(STEP_SIZES))
    time_limit_s: float = 600.0
    timeout_margin_s: float = 300.0  # build + restore + verify, on top of the solver limit
    state_timeout_s: float = 3600.0
    residual_tol: float = 1e-6
    residual_abs_floor: float = 1e-8
    ground_truth_only: bool = False  # config check: run only each problem's ground truth
    residual_abs_tol: float = 1e-10
    agreement_rtol: float = 1e-4
    rebuild_state: bool = False
    excluded: list = field(default_factory=list)  # [{"problem": ..., "reason": ...}] (benchmarks.yaml)
    continuation: bool = True  # prove hard step targets feasible when the ground truth fails directly
    with_ground_truth: bool = False  # add each problem's own ground truth to its solvers (sweep runs)
    sweep: dict | None = None  # {"id", "stage", "variants"} for a sweep run (recorded in settings)


def _popen_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the process and its children (e.g. the ipopt executable it started)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_subprocess(args: list[str], out_path: Path, timeout_s: float) -> tuple[int | None, bool, float]:
    """Run ``args`` with stdout/stderr going to ``out_path``.

    Returns ``(returncode, timed_out, elapsed)``.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    with open(out_path, "w", encoding="utf-8", errors="replace") as out:
        proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, **_popen_kwargs())
        try:
            rc = proc.wait(timeout=timeout_s)
            return rc, False, time.perf_counter() - t
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            return None, True, time.perf_counter() - t
        except BaseException:  # Ctrl+C / cancel: the child is in its own process group, so stop it too
            _kill_tree(proc)
            raise


def _tail(path: Path, n: int = 40) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except FileNotFoundError:
        return ""


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def _cached_ok(path: Path, settings: RunSettings) -> bool:
    if not path.exists() or settings.rebuild_state:
        return False
    try:
        ModelState.load(path)  # rejects files from an older state schema
        return True
    except (StateMismatchError, ValueError):
        return False  # stale or corrupt cache entry: rebuild it


def ensure_state(problem: str, cache_dir: Path, out_dir: Path, settings: RunSettings,
                 stage: str = "initialized", initialized: Path | None = None) -> tuple[Path, str | None]:
    """Make sure a cached state exists. Returns ``(path, error or None)``."""
    cfg = load_problem(problem)
    path = state_path(cfg, cache_dir, stage)
    if _cached_ok(path, settings):
        return path, None
    log = out_dir / "state" / f"{_safe(problem)}.{stage}.out"
    args = [sys.executable, "-m", "pse_nlp_benchmarker.state.cache", problem, str(path), "--stage", stage]
    if stage == "solved":
        args += ["--initialized", str(initialized), "--time-limit", str(settings.time_limit_s),
                 "--residual-tol", str(settings.residual_tol),
                 "--residual-abs-floor", str(settings.residual_abs_floor),
                 "--residual-abs-tol", str(settings.residual_abs_tol),
                 "--log", str(out_dir / "state" / f"{_safe(problem)}.solved.solver.log")]
    path.unlink(missing_ok=True)
    rc, timed_out, elapsed = run_subprocess(args, log, settings.state_timeout_s)
    if timed_out:
        return path, f"{stage} state build timed out after {elapsed:.0f} s\n{_tail(log)}"
    if rc != 0 or not path.exists():
        return path, f"{stage} state build failed (exit code {rc})\n{_tail(log)}"
    return path, None


def run_case_subprocess(spec: dict, settings: RunSettings) -> dict:
    case_dir = Path(spec["case_dir"])
    case_dir.mkdir(parents=True, exist_ok=True)
    for stale in (RESULT_FILE, "solver.log"):
        (case_dir / stale).unlink(missing_ok=True)
    spec_path = case_dir / "spec.json"
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    out = case_dir / "worker.out"
    rc, timed_out, elapsed = run_subprocess(
        [sys.executable, "-m", "pse_nlp_benchmarker.worker", str(spec_path)],
        out,
        settings.time_limit_s + settings.timeout_margin_s,
    )
    result_file = case_dir / RESULT_FILE
    if not timed_out and result_file.exists():
        with open(result_file, encoding="utf-8") as f:
            return json.load(f)
    result = base_result(spec)
    if timed_out:
        result.update(
            status="time_limit",
            wall_time_s=elapsed,
            error=f"killed by runner after {elapsed:.0f} s (solver limit {settings.time_limit_s:.0f} s "
            f"+ margin {settings.timeout_margin_s:.0f} s)\n{_tail(out)}",
        )
    else:
        result.update(status="crash", error=f"worker exited with code {rc} and wrote no result\n{_tail(out)}")
    if (case_dir / "solver.log").exists():
        result["log_path"] = "solver.log"
    return result


def _relativize(result: dict, case_dir: Path, out_dir: Path) -> None:
    if result.get("log_path"):
        result["log_path"] = (case_dir / result["log_path"]).relative_to(out_dir).as_posix()
    info = result.get("solver_info") or {}
    if info.get("report_path"):
        info["report_path"] = (case_dir / info["report_path"]).relative_to(out_dir).as_posix()
    worker_out = case_dir / "worker.out"
    result["worker_output_path"] = worker_out.relative_to(out_dir).as_posix() if worker_out.exists() else None


def _rel_diff(a, b) -> float:
    if a is None or b is None:
        return math.inf
    return abs(a - b) / (abs(b) if b != 0 else 1.0)


def _agreement(c: dict, ref_outputs: dict, ref_objective, reference: str, rtol: float) -> dict:
    mine = c.get("key_outputs") or {}
    # an output the reference itself couldn't evaluate (None) can't be compared
    outputs = {name: _rel_diff(mine.get(name), ref_val) for name, ref_val in (ref_outputs or {}).items()
               if ref_val is not None}
    if ref_objective is not None:
        outputs["objective"] = _rel_diff(c.get("objective"), ref_objective)
    worst = max(outputs.values(), default=0.0)
    return {
        "reference": reference,
        "rtol": rtol,
        "max_rel_diff": worst if math.isfinite(worst) else None,
        "agrees": bool(worst <= rtol),
        "rel_diff": {k: (v if math.isfinite(v) else None) for k, v in outputs.items()},
    }


def score_group(cases: list[dict], rtol: float, step: str = "base", continuation: dict | None = None,
                ground_truth: str = GROUND_TRUTH, reference: dict | None = None) -> None:
    """Scoring, feasibility evidence and solution agreement for one (problem, track, step) group.

    Ground-truth rule:

    * **Base cases** (square/base, optimize/base): the ground truth must reach a
      verified solution itself, otherwise the group is unscored.
    * **Step cases** (small/medium/large) are meant to be hard and need not be solved
      by the ground truth directly. The target only has to be feasible in practice.
      Evidence, in order of preference:
      1. the ground truth solved it directly;
      2. the ground truth reached it by continuation (``continuation.py``);
      3. any solver in the run reached a verified solution.

      Without any evidence the group is unscored.

    Agreement compares each verified solver with the reference solution: the
    ground truth's direct solution, or the continuation's when the direct solve
    failed. With "any solver" evidence alone there is no reference to compare with.

    ``ground_truth`` is the problem's ground-truth solver (``cfg.ground_truth``).

    ``reference`` is the square/base ground-truth case, for a ``cold`` group: the same
    square problem, solved from the initialized point. If it is verified, the group is
    scored and every verified solver (the ground truth too) is compared with it, so
    agreement flags a cold start that lands on a different solution. Without it, a cold
    group follows the step rule (ground truth directly, else any solver).
    """
    GT = ground_truth
    gt = next((c for c in cases if c["solver"] == GT), None)
    if gt is None:
        for c in cases:
            c["scored"], c["exclusion_reason"] = None, f"ground truth ({GT}) not in this run"
        return
    cont_ok = bool(continuation and continuation.get("status") == "feasible")
    solved_by = [c["solver"] for c in cases if c["verified_solved"]]
    if reference is not None and reference.get("verified_solved"):
        evidence = "ground truth" if gt["verified_solved"] else "ground truth (initialized start)"
        ref = (reference.get("key_outputs"), reference.get("objective"), f"{GT} (initialized start)")
    elif gt["verified_solved"]:
        evidence, ref = "ground truth", (gt.get("key_outputs"), gt.get("objective"), GT)
    elif step == "base":
        evidence, ref = None, None
        reason = f"ground truth ({GT}) did not solve the base case (status {gt['status']})"
    elif cont_ok:
        evidence = "continuation"
        ref = (continuation.get("key_outputs"), continuation.get("objective"), f"{GT} (continuation)")
    elif solved_by:
        evidence, ref = f"solved by {', '.join(solved_by)}", None
    else:
        evidence, ref = None, None
        reason = ("no evidence the target is feasible: the ground truth failed directly and by continuation, "
                  "and no solver reached a verified solution")
    feas = {
        "evidence": evidence,
        "ground_truth_direct": bool(gt["verified_solved"]),
        "continuation": _continuation_summary(continuation) if continuation else None,
    }
    for c in cases:
        c["feasibility"] = feas
        if evidence is None:
            c["scored"], c["exclusion_reason"] = False, reason
            continue
        c["scored"], c["exclusion_reason"] = True, None
        if ref is None or not c["verified_solved"] or (c is gt and ref[2] == GT):
            continue
        c["agreement"] = _agreement(c, ref[0], ref[1], ref[2], rtol)


def _continuation_summary(cont: dict) -> dict:
    return {k: cont.get(k) for k in ("status", "reached_fraction", "solves", "total_iterations", "wall_time_s",
                                     "target", "base_value", "target_value", "objective", "key_outputs")} | {
        "substeps": [s.get("fraction") for s in cont.get("substeps", []) if s.get("verified")]}


def run_continuation_subprocess(spec: dict, settings: "RunSettings") -> dict:
    """Ground-truth continuation for a step case, in its own subprocess."""
    case_dir = Path(spec["case_dir"]).parent / "_continuation"
    cspec = dict(spec, mode="continuation", solver=load_problem(spec["problem"]).ground_truth, case_dir=str(case_dir),
                 case_id=spec["case_id"].rsplit("/", 1)[0] + "/_continuation")
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / RESULT_FILE).unlink(missing_ok=True)
    with open(case_dir / "spec.json", "w", encoding="utf-8") as f:
        json.dump(cspec, f, indent=2)
    rc, timed_out, elapsed = run_subprocess(
        [sys.executable, "-m", "pse_nlp_benchmarker.worker", str(case_dir / "spec.json")],
        case_dir / "worker.out", settings.time_limit_s + settings.timeout_margin_s)
    if not timed_out and (case_dir / RESULT_FILE).exists():
        with open(case_dir / RESULT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"mode": "continuation", "status": "error", "wall_time_s": elapsed,
            "error": "timed out" if timed_out else f"worker exited with code {rc}"}


def load_schema() -> dict:
    path = resources.files("pse_nlp_benchmarker") / "schema" / "results.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_results(results: dict) -> None:
    import jsonschema

    jsonschema.validate(results, load_schema())


def _ordered_solvers(solvers: list[str], ground_truth: str = GROUND_TRUTH) -> list[str]:
    """The problem's ground truth first (it decides scoring and continuation)."""
    return ([ground_truth] if ground_truth in solvers else []) + [s for s in solvers if s != ground_truth]


def run_benchmark(settings: RunSettings, out_dir: str | os.PathLike, cache_dir: str | os.PathLike,
                  log=print) -> dict:
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = _dt.datetime.now(_dt.timezone.utc)
    env = capture_environment()
    cases: list[dict] = []
    ground_truths: dict[str, str] = {}
    for problem in settings.problems:
        cfg = load_problem(problem)
        ground_truths[problem] = cfg.ground_truth
        solvers = [cfg.ground_truth] if settings.ground_truth_only else settings.solvers
        if settings.with_ground_truth and cfg.ground_truth not in solvers:
            solvers = [cfg.ground_truth] + solvers  # scoring needs the problem's own ground truth
        # cold has only a base step: it runs whenever the track is selected
        wanted = [(t, s) for (t, s) in cfg.cases() if t in settings.tracks and (s in settings.steps or t == "cold")]
        log(f"[state] {problem} ...")
        init_path, init_err = ensure_state(problem, cache_dir, out_dir, settings, "initialized")
        solved_path, solved_err = None, None
        if any(cfg.needs_solved_state(t, s) for t, s in wanted):
            if init_err is None:
                solved_path, solved_err = ensure_state(problem, cache_dir, out_dir, settings, "solved", init_path)
            else:
                solved_err = "initialized state failed"
            if solved_err:
                log(f"[state] {problem}: solved state unavailable ({solved_err.splitlines()[0]})")
        for track, step in wanted:
            group = []
            for solver in _ordered_solvers(solvers, cfg.ground_truth):
                case_id = f"{problem}/{track}/{step}/{solver}"
                case_dir = out_dir / "cases" / _safe(problem) / track / step / _safe(solver)
                spec = {
                    "case_id": case_id,
                    "problem": problem,
                    "track": track,
                    "step": step,
                    "solver": solver,
                    "state_paths": {
                        "initialized": str(init_path.resolve()),
                        "solved": str(solved_path.resolve()) if solved_path else None,
                    },
                    "case_dir": str(case_dir.resolve()),
                    "time_limit_s": settings.time_limit_s,
                    "residual_tol": settings.residual_tol,
                    "residual_abs_floor": settings.residual_abs_floor,
                    "residual_abs_tol": settings.residual_abs_tol,
                }
                needs_solved = cfg.needs_solved_state(track, step)
                if init_err is not None and cfg.needs_initialized_state(track):
                    result = base_result(spec)
                    result.update(status="build_failed", error=init_err)
                elif needs_solved and solved_err is not None:
                    result = base_result(spec)
                    result.update(status="state_failed", error=f"solved base state unavailable: {solved_err}")
                else:
                    result = run_case_subprocess(spec, settings)
                _relativize(result, case_dir, out_dir)
                group.append(result)
            continuation = None
            gt = next((c for c in group if c["solver"] == cfg.ground_truth), None)
            if step != "base" and gt is not None and not gt["verified_solved"] and gt["status"] not in (
                    "build_failed", "state_failed", "config_failed", "solver_unavailable") and settings.continuation:
                log(f"  {problem}/{track}/{step}: ground truth failed directly; trying continuation ...")
                continuation = run_continuation_subprocess(
                    {**spec, "case_dir": str((out_dir / "cases" / _safe(problem) / track / step / "x").resolve())},
                    settings)
                log(f"  {problem}/{track}/{step}: continuation {continuation.get('status')} "
                    f"({continuation.get('solves')} solves, reached {continuation.get('reached_fraction')})")
            reference = None
            if track == "cold":
                reference = next((c for c in cases if c["problem"] == problem and c["track"] == "square"
                                  and c["step"] == "base" and c["solver"] == cfg.ground_truth), None)
            # cold has only a base step, but without a reference it follows the step rule
            score_group(group, settings.agreement_rtol, step=COLD if track == COLD else step, continuation=continuation,
                        ground_truth=cfg.ground_truth, reference=reference)
            for result in group:
                log(_summary_line(result))
            cases.extend(group)
    results = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "problems": settings.problems,
            "solvers": settings.solvers,
            "tracks": settings.tracks,
            "steps": settings.steps,
            "time_limit_s": settings.time_limit_s,
            "timeout_margin_s": settings.timeout_margin_s,
            "residual_tol": settings.residual_tol,
            "residual_abs_floor": settings.residual_abs_floor,
            "residual_abs_tol": settings.residual_abs_tol,
            "agreement_rtol": settings.agreement_rtol,
            "excluded": settings.excluded,
            "ground_truth": ground_truths,
            **({"sweep": settings.sweep} if settings.sweep else {}),
        },
        "environment": env,
        "cases": cases,
    }
    validate_results(results)
    tmp = out_dir / "results.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    os.replace(tmp, out_dir / "results.json")
    return results


def _fmt(x, spec):
    return format(x, spec) if isinstance(x, (int, float)) else "-"


def _summary_line(r: dict) -> str:
    ok = "yes" if r["verified_solved"] else "no"
    opts = r.get("options_check") or {}
    flags = []
    if not opts.get("ok", True):
        flags.append("OPTIONS-MISMATCH")
    if r.get("scored") is False:
        flags.append("unscored")
    agr = r.get("agreement")
    if agr and not agr["agrees"]:
        flags.append(f"DIFFERENT-SOLUTION({_fmt(agr['max_rel_diff'], '.1e')})")
    step = (r.get("case_info") or {}).get("step") or {}
    if step.get("base_mismatch"):
        flags.append("BASE-VALUE-CHANGED")
    return (
        f"  {r['case_id']:<58} {r['status'] or '-':<18} verified={ok:<3} "
        f"iters={_fmt(r['iterations'], 'd'):>5} wall={_fmt(r['wall_time_s'], '.2f'):>8}s  {' '.join(flags)}"
    ).rstrip()
