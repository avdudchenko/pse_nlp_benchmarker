"""Run a list of benchmark cases, each in its own subprocess, and merge the results.

For each problem the runner:

1. ensures the initialized state exists, building it in a subprocess if needed;
2. runs every (problem, track, step, solver) case in a worker subprocess with a hard
   timeout, so a crash or hang only loses that one case;
3. merges the cases into ``<out_dir>/results.json`` and validates it against the
   results schema.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from pse_nlp_benchmarker.environment import capture_environment
from pse_nlp_benchmarker.problems.config import load_problem
from pse_nlp_benchmarker.state.cache import state_path
from pse_nlp_benchmarker.state.model_state import ModelState, StateMismatchError
from pse_nlp_benchmarker.worker import RESULT_FILE, base_result

RESULTS_SCHEMA_VERSION = 1


@dataclass
class RunSettings:
    problems: list[str]
    solvers: list[str]
    tracks: list[str] = field(default_factory=lambda: ["square"])
    time_limit_s: float = 900.0
    timeout_margin_s: float = 300.0  # build + restore + verify, on top of the solver limit
    state_timeout_s: float = 3600.0
    residual_tol: float = 1e-6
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


def ensure_state(problem: str, cache_dir: Path, out_dir: Path, settings: RunSettings) -> tuple[Path, str | None]:
    """Make sure the initialized state exists. Returns ``(path, error or None)``."""
    cfg = load_problem(problem)
    path = state_path(cfg, cache_dir)
    if path.exists() and not settings.rebuild_state:
        try:
            ModelState.load(path)  # rejects files from an older state schema
            return path, None
        except (StateMismatchError, ValueError):
            pass  # stale or corrupt cache entry: rebuild it
    log = out_dir / "state" / f"{_safe(problem)}.out"
    rc, timed_out, elapsed = run_subprocess(
        [sys.executable, "-m", "pse_nlp_benchmarker.state.cache", problem, str(path)],
        log,
        settings.state_timeout_s,
    )
    if timed_out:
        return path, f"state build timed out after {elapsed:.0f} s\n{_tail(log)}"
    if rc != 0 or not path.exists():
        return path, f"state build failed (exit code {rc})\n{_tail(log)}"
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
    worker_out = case_dir / "worker.out"
    result["worker_output_path"] = worker_out.relative_to(out_dir).as_posix() if worker_out.exists() else None


def load_schema() -> dict:
    path = resources.files("pse_nlp_benchmarker") / "schema" / "results.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_results(results: dict) -> None:
    import jsonschema

    jsonschema.validate(results, load_schema())


def run_benchmark(settings: RunSettings, out_dir: str | os.PathLike, cache_dir: str | os.PathLike,
                  log=print) -> dict:
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = _dt.datetime.now(_dt.timezone.utc)
    env = capture_environment()
    cases = []
    for problem in settings.problems:
        log(f"[state] {problem} ...")
        spath, state_error = ensure_state(problem, cache_dir, out_dir, settings)
        for track in settings.tracks:
            for step in ["base"]:  # step sizes arrive in M2
                for solver in settings.solvers:
                    case_id = f"{problem}/{track}/{step}/{solver}"
                    case_dir = out_dir / "cases" / _safe(problem) / track / step / _safe(solver)
                    spec = {
                        "case_id": case_id,
                        "problem": problem,
                        "track": track,
                        "step": step,
                        "solver": solver,
                        "state_path": str(spath.resolve()),
                        "case_dir": str(case_dir.resolve()),
                        "time_limit_s": settings.time_limit_s,
                        "residual_tol": settings.residual_tol,
                    }
                    if state_error is not None:
                        result = base_result(spec)
                        result.update(status="build_failed", error=state_error)
                    else:
                        result = run_case_subprocess(spec, settings)
                    _relativize(result, case_dir, out_dir)
                    cases.append(result)
                    log(_summary_line(result))
    results = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "problems": settings.problems,
            "solvers": settings.solvers,
            "tracks": settings.tracks,
            "time_limit_s": settings.time_limit_s,
            "timeout_margin_s": settings.timeout_margin_s,
            "residual_tol": settings.residual_tol,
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
    opt_flag = "" if opts.get("ok", True) else "  OPTIONS-MISMATCH"
    return (
        f"  {r['case_id']:<55} {r['status'] or '-':<18} verified={ok:<3} "
        f"iters={_fmt(r['iterations'], 'd'):>5} wall={_fmt(r['wall_time_s'], '.2f'):>8}s{opt_flag}"
    )
