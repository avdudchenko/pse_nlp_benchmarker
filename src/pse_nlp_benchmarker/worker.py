"""Run ONE benchmark case in this process and write its RunResult JSON.

The runner starts one worker subprocess per case, so a crash or hang only loses that
case::

    python -m pse_nlp_benchmarker.worker <case spec JSON>

The case spec holds: ``problem``, ``track``, ``step``, ``solver``, ``state_path``,
``case_dir``, ``time_limit_s``, ``residual_tol``, ``case_id``. The worker writes
``result.json`` and ``solver.log`` into ``case_dir``.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

RESULT_FILE = "result.json"
LOG_FILE = "solver.log"


def base_result(spec: dict) -> dict:
    """Skeleton RunResult. The runner also uses it for cases whose worker died."""
    return {
        "case_id": spec["case_id"],
        "problem": spec["problem"],
        "track": spec["track"],
        "step": spec["step"],
        "solver": spec["solver"],
        "status": None,
        "verified_solved": False,
        "termination_message": None,
        "iterations": None,
        "retries": {"count": 0, "strategies": [], "iterations_per_attempt": []},
        "wall_time_s": None,
        "solver_time_s": None,
        "build_time_s": None,
        "objective": None,
        "verification": None,
        "size": None,
        "options": None,
        "options_check": None,
        "solver_info": None,
        "log_path": None,
        "error": None,
        "case_info": None,
        "key_outputs": None,
        "scored": None,
        "exclusion_reason": None,
        "agreement": None,
        "start_point": None,
        "variant": None,
    }


def _write(case_dir: Path, result: dict) -> None:
    tmp = case_dir / (RESULT_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    os.replace(tmp, case_dir / RESULT_FILE)


def run_case(spec: dict) -> dict:
    from pse_nlp_benchmarker.diagnostics import start_point_record
    from pse_nlp_benchmarker.metrics import objective_value, prime_external_functions, verify_solution
    from pse_nlp_benchmarker.problems.apply import CaseSetupError, key_outputs
    from pse_nlp_benchmarker.problems.config import BuildError, ConfigError, load_problem
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.solvers.ipopt_log import read_ipopt_log
    from pse_nlp_benchmarker.solvers.options import check_options
    from pse_nlp_benchmarker.state.model_state import StateMismatchError

    case_dir = Path(spec["case_dir"])
    case_dir.mkdir(parents=True, exist_ok=True)
    result = base_result(spec)

    # ---- build + setup + restore + track/step (see problems/apply.py for the recipe)
    try:
        cfg = load_problem(spec["problem"])
        m, timings, case_info = prepare_case(cfg, spec)
        prime_external_functions(m)  # before any PyNumero use (wtscale scaling, Uno, verification)
        result["build_time_s"] = timings["total"]
        result["case_info"] = case_info
    except BuildError:
        result.update(status="build_failed", error=traceback.format_exc())
        return result
    except (StateMismatchError, FileNotFoundError):
        result.update(status="state_failed", error=traceback.format_exc())
        return result
    except (CaseSetupError, ConfigError):
        result.update(status="config_failed", error=traceback.format_exc())
        return result
    except Exception:
        result.update(status="build_failed", error=traceback.format_exc())
        return result

    # ---- solve
    adapter = get_adapter(spec["solver"])
    if not adapter.available():
        result.update(status="solver_unavailable", error=f"solver {adapter.id} is not installed or not runnable here")
        return result
    result["variant"] = getattr(adapter, "variant", None)
    # ---- the starting point, before the solve (residuals, variables near a bound)
    start_ver, start_err = None, None
    try:
        start_ver = verify_solution(m, tol=float(spec.get("residual_tol", 1e-6)),
                                    abs_floor=float(spec.get("residual_abs_floor", 1e-8)),
                                    abs_tol=float(spec.get("residual_abs_tol", 1e-10)))
    except Exception as exc:  # e.g. variables without a value on a cold start
        start_err = f"{type(exc).__name__}: {exc}"
    log_path = case_dir / LOG_FILE
    t = time.perf_counter()
    outcome = adapter.solve(m, str(log_path), float(spec["time_limit_s"]))
    result["wall_time_s"] = time.perf_counter() - t

    # ---- parse what the solver reported
    status = None
    unused_options: list = []
    log = None
    if adapter.log_family == "ipopt":
        log = read_ipopt_log(log_path)
        result["log_path"] = LOG_FILE if log.found else None
        result["iterations"] = log.iterations  # total over all attempts
        rep_total = (outcome.report or {}).get("total_iterations")
        if rep_total is not None and rep_total > (log.iterations or 0):
            result["iterations"] = rep_total  # Pounce's second-opinion ladder, rungs the log can't count
        result["retries"] = _retries(log, outcome.report)
        result["solver_time_s"] = log.solver_time_s
        result["termination_message"] = log.exit_message
        result["solver_info"] = {
            "name": (log.solver or "ipopt").lower(),
            "version": log.version,
            "linear_solver": log.linear_solver,
            "report_path": (outcome.report or {}).get("path"),
        }
        status = log.status
        effective = log.user_options
        unused_options = log.unused_options
        result["options_check"] = check_options(
            adapter.id, effective, writer_config=outcome.writer_config, linear_solver=log.linear_solver
        )
    elif adapter.log_family == "report":
        # in-process solvers (Uno via unopy): the adapter reports results directly
        rep = outcome.report or {}
        result["log_path"] = LOG_FILE if log_path.exists() else None
        result["iterations"] = rep.get("iterations")
        result["retries"]["iterations_per_attempt"] = [rep["iterations"]] if rep.get("iterations") is not None else []
        result["solver_time_s"] = rep.get("solver_time_s")
        result["termination_message"] = rep.get("message")
        result["solver_info"] = {**(rep.get("solver_info") or {}), "report": {k: v for k, v in rep.items() if k != "solver_info"}}
        status = rep.get("status")
        effective = outcome.requested_options
        result["options_check"] = check_options(adapter.id, effective, writer_config=outcome.writer_config)
    else:
        effective = outcome.requested_options
        result["options_check"] = check_options(adapter.id, effective, writer_config=outcome.writer_config)
        result["termination_message"] = outcome.termination
        status = outcome.termination if outcome.termination in ("optimal",) else None

    result["options"] = {
        "effective": effective,
        "requested": outcome.requested_options,
        "writer_config": outcome.writer_config,
        "scaling_mode": outcome.scaling_mode,
        "time_limit_option": outcome.time_limit_option,
        "unused": unused_options,
    }
    result["start_point"] = start_point_record(start_ver, log, start_err)
    if status is None and adapter.log_family == "ipopt" and not log.exit_message:
        # no solver run to log: the NL writer's linear presolve settled it (every variable
        # eliminated, or the constraints proven infeasible), and Pyomo reports that directly
        status = _termination_status(outcome.termination)
    if outcome.exception:
        result["error"] = outcome.exception
        if status is None or status in ("optimal", "acceptable"):
            # a failure after a logged success (e.g. the solution didn't load) isn't a solve
            status = "solver_error"
    if status is None:
        status = "solver_error"
        result["error"] = result["error"] or f"no exit status found (termination={outcome.termination!r})"
    result["status"] = status

    # ---- independent verification at the returned point
    try:
        ver = verify_solution(m, tol=float(spec.get("residual_tol", 1e-6)),
                              abs_floor=float(spec.get("residual_abs_floor", 1e-8)),
                              abs_tol=float(spec.get("residual_abs_tol", 1e-10)))
        result["verification"] = ver
        result["size"] = {k: ver.get(k) for k in ("n_vars", "n_cons", "nnz_jac")}
        result["verified_solved"] = status in ("optimal", "acceptable") and ver["passed"]
    except Exception:
        result["verification"] = {"error": traceback.format_exc()}
    result["objective"] = objective_value(m)
    result["key_outputs"] = key_outputs(m, cfg)
    return result


def _termination_status(termination: str | None) -> str | None:
    """Status from a Pyomo termination condition (legacy ``optimal`` / ``infeasible`` or
    contrib ``TerminationCondition.convergenceCriteriaSatisfied`` / ``provenInfeasible``)."""
    t = (termination or "").lower()
    if "optimal" in t or "convergencecriteriasatisfied" in t:
        return "optimal"
    if "infeasible" in t:
        return "infeasible"
    return None


def _retries(log, report) -> dict:
    """Internal retry attempts (Pounce), from the JSON report if present, else the log.

    ``count`` is the number of extra attempts. ``iterations_per_attempt`` comes from
    the log, which prints one statistics block per attempt.
    """
    records = (report or {}).get("retries") or []
    attempts = log.iterations_per_attempt
    count = len(records) if report is not None else max(0, len(attempts) - 1)
    return {
        "count": count,
        "strategies": [r["strategy"] for r in records],
        "iterations_per_attempt": list(attempts),
        "promoted": any(r.get("promoted") for r in records) if records else None,
        "records": records,
        "source": "report" if report is not None else "log",
    }


def _var_values(m) -> dict:
    """Value of every variable on ``m``, by fully qualified name."""
    from pyomo.environ import Var

    return {v.name: v.value for v in m.component_data_objects(Var, descend_into=True)}


def _reset_free_vars(m, values: dict) -> int:
    """Set each unfixed variable that ``values`` names back to that value (None
    included: the solver then picks its own start). Fixed variables keep theirs.
    Returns the number of variables reset."""
    from pyomo.environ import Var

    n = 0
    for v in m.component_data_objects(Var, descend_into=True):
        if not v.fixed and v.name in values:
            v.set_value(values[v.name], skip_validation=True)
            n += 1
    return n


def prepare_case(cfg, spec: dict):
    """Assemble the model for one (track, step) case.

    Returns ``(model, timings, case_info)``. Raises CaseSetupError when the config
    produces an invalid problem (wrong degrees of freedom, unbounded decision
    variables, unfixed step target, ...).
    """
    from pse_nlp_benchmarker.problems.apply import (
        CaseSetupError,
        apply_section,
        apply_step,
        check_optimize,
        check_square,
        ensure_benchmark_block,
    )
    from pse_nlp_benchmarker.state.cache import restore_model

    track, step = spec["track"], spec["step"]
    if track not in cfg.tracks():
        raise CaseSetupError(f"{cfg.id} has no {track!r} section")
    if step not in cfg.steps_for(track):
        raise CaseSetupError(f"{cfg.id} defines no steps for track {track!r}")
    paths = spec["state_paths"]
    info: dict = {"start": None, "dof": None, "decision_vars": [], "step": None}

    def square_section(m):
        ensure_benchmark_block(m, cfg)
        apply_section(m, cfg, cfg.square, "square")

    if track == "cold":
        # cold start: the square/base problem (fixed values, params and active
        # constraints from the initialized state) with every free variable put back
        # at the value the setup steps leave it, i.e. before any initialization
        cold_values: dict = {}
        m, timings = restore_model(cfg, paths["initialized"], before_restore=lambda b: cold_values.update(_var_values(b)))
        square_section(m)
        info["reset_vars"] = _reset_free_vars(m, cold_values)
        info["start"] = "cold"
    elif not cfg.needs_solved_state(track, step):
        m, timings = restore_model(cfg, paths["initialized"])
        square_section(m)
        info["start"] = "initialized"
    else:
        m, timings = restore_model(cfg, paths["solved"], before_restore=square_section)
        info["start"] = "solved"
    if track == "optimize":
        sec = apply_section(m, cfg, cfg.optimize, "optimize")
        info["decision_vars"] = sec.decision_vars
    if step != "base":
        info["step"] = apply_step(m, cfg, track, step)
    elif track in cfg.step:
        # base case: record the target's base value / mismatch without running the
        # step's apply section (continuation asks for it, to start from the stepped form)
        info["step"] = apply_step(m, cfg, track, "base", run_apply=bool(spec.get("step_apply_at_base")))
    if track in ("square", "cold"):
        info["dof"] = check_square(m)
    else:
        from pse_nlp_benchmarker.problems.apply import SectionInfo

        info["dof"] = check_optimize(m, SectionInfo(decision_vars=info["decision_vars"]))
    return m, timings, info


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m pse_nlp_benchmarker.worker <case spec JSON>", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        spec = json.load(f)
    case_dir = Path(spec["case_dir"])
    case_dir.mkdir(parents=True, exist_ok=True)
    if spec.get("mode") == "continuation":
        from pse_nlp_benchmarker.continuation import run_continuation

        _write(case_dir, run_continuation(spec))
        return 0
    try:
        result = run_case(spec)
    except Exception:
        result = base_result(spec)
        result.update(status="crash", error=traceback.format_exc())
    _write(case_dir, result)
    return 0


if __name__ == "__main__":  # required on Windows: Pyomo spawns helper processes
    sys.exit(main())
