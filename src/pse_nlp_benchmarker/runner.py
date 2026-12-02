"""Run benchmark cases, each in its own subprocess, and merge the results.

For each problem the runner:

1. ensures the initialized state exists, plus the solved state when any optimize or
   step case is requested, building each in its own subprocess if needed;
2. runs every (track, step) case for every solver in a worker subprocess with a hard
   timeout, so a crash or hang only loses that one case. In each (problem, track,
   step) group the ground truth (``ipopt-watertap``) runs first;
3. scores each group against the ground truth:

   - if the ground truth did not reach a verified solution, the case doesn't count
     against the other solvers (``scored=false``, PLAN.md section 4);
   - each solver's ``key_outputs`` are compared with the ground truth's to flag a
     different local solution (``agreement``);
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
from pse_nlp_benchmarker.problems.config import STEP_SIZES, TRACKS, load_problem
from pse_nlp_benchmarker.state.cache import GROUND_TRUTH, state_path
from pse_nlp_benchmarker.state.model_state import ModelState, StateMismatchError
from pse_nlp_benchmarker.worker import RESULT_FILE, base_result

RESULTS_SCHEMA_VERSION = 1


@dataclass
class RunSettings:
    problems: list[str]
    solvers: list[str]
    tracks: list[str] = field(default_factory=lambda: list(TRACKS))
    steps: list[str] = field(default_factory=lambda: list(STEP_SIZES))
    time_limit_s: float = 900.0
    timeout_margin_s: float = 300.0  # build + restore + verify, on top of the solver limit
    state_timeout_s: float = 3600.0
    residual_tol: float = 1e-6
    residual_abs_floor: float = 1e-8
    residual_abs_tol: float = 1e-10
    agreement_rtol: float = 1e-4
    rebuild_state: bool = False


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


def score_group(cases: list[dict], rtol: float) -> None:
    """Mark scoring and solution agreement for one (problem, track, step) group."""
    gt = next((c for c in cases if c["solver"] == GROUND_TRUTH), None)
    for c in cases:
        if gt is None:
            c["scored"], c["exclusion_reason"] = None, f"ground truth ({GROUND_TRUTH}) not in this run"
            continue
        if not gt["verified_solved"]:
            c["scored"] = False
            c["exclusion_reason"] = f"ground truth ({GROUND_TRUTH}) did not reach a verified solution (status {gt['status']})"
            continue
        c["scored"], c["exclusion_reason"] = True, None
        if c is gt or not c["verified_solved"]:
            continue
        ref, mine = gt.get("key_outputs") or {}, c.get("key_outputs") or {}
        outputs = {}
        for name, ref_val in ref.items():
            outputs[name] = _rel_diff(mine.get(name), ref_val)
        if gt.get("objective") is not None:
            outputs["objective"] = _rel_diff(c.get("objective"), gt["objective"])
        worst = max(outputs.values(), default=0.0)
        c["agreement"] = {
            "reference": GROUND_TRUTH,
            "rtol": rtol,
            "max_rel_diff": worst if math.isfinite(worst) else None,
            "agrees": bool(worst <= rtol),
            "rel_diff": {k: (v if math.isfinite(v) else None) for k, v in outputs.items()},
        }


def load_schema() -> dict:
    path = resources.files("pse_nlp_benchmarker") / "schema" / "results.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_results(results: dict) -> None:
    import jsonschema

    jsonschema.validate(results, load_schema())


def _ordered_solvers(solvers: list[str]) -> list[str]:
    return ([GROUND_TRUTH] if GROUND_TRUTH in solvers else []) + [s for s in solvers if s != GROUND_TRUTH]


def run_benchmark(settings: RunSettings, out_dir: str | os.PathLike, cache_dir: str | os.PathLike,
                  log=print) -> dict:
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = _dt.datetime.now(_dt.timezone.utc)
    env = capture_environment()
    cases: list[dict] = []
    for problem in settings.problems:
        cfg = load_problem(problem)
        wanted = [(t, s) for (t, s) in cfg.cases() if t in settings.tracks and s in settings.steps]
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
            for solver in _ordered_solvers(settings.solvers):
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
                if init_err is not None:
                    result = base_result(spec)
                    result.update(status="build_failed", error=init_err)
                elif needs_solved and solved_err is not None:
                    result = base_result(spec)
                    result.update(status="state_failed", error=f"solved base state unavailable: {solved_err}")
                else:
                    result = run_case_subprocess(spec, settings)
                _relativize(result, case_dir, out_dir)
                group.append(result)
            score_group(group, settings.agreement_rtol)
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
