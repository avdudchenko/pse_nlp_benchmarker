"""Feasibility by continuation: is a step target reachable "in practice"?

Step cases (small/medium/large) are meant to be hard: harder than the ground truth
(``ipopt-watertap``) solves directly. To score them fairly, the target must still be
feasible. The ground truth walks from the solved base point to the target in
substeps, each starting from the previous solution. If it gets there, the target is
feasible, and the final point becomes the reference solution that other solvers'
results are compared with.

Substeps are adaptive:

* start with a fraction ``1 / initial_substeps`` of the distance;
* after a verified substep, grow the step by 1.5x;
* after a failed substep, restore the last good point (ModelState, in memory) and
  halve the step;
* give up when the step falls below ``min_fraction`` of the full distance, after
  ``max_solves`` solves, or when the time budget runs out.

Every substep must pass the same independent verification as a benchmark case.

Run in a subprocess by the runner (``worker.py`` with ``"mode": "continuation"``),
only for step cases where the ground truth did not solve the target directly.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

GROUND_TRUTH = "ipopt-watertap"  # default; each problem config names its own (cfg.ground_truth)
DEFAULTS = {"initial_substeps": 8, "min_fraction": 1.0 / 512, "max_solves": 60, "grow": 1.5}


def run_continuation(spec: dict) -> dict:
    from pse_nlp_benchmarker.metrics import objective_value, prime_external_functions, verify_solution
    from pse_nlp_benchmarker.problems.apply import key_outputs, set_target, step_target
    from pse_nlp_benchmarker.problems.config import load_problem
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.solvers.ipopt_log import read_ipopt_log
    from pse_nlp_benchmarker.state.model_state import ModelState
    from pse_nlp_benchmarker.worker import prepare_case

    opts = {**DEFAULTS, **(spec.get("continuation") or {})}
    case_dir = Path(spec["case_dir"])
    case_dir.mkdir(parents=True, exist_ok=True)
    out = {"mode": "continuation", "case_id": spec["case_id"], "solver": GROUND_TRUTH, "status": None,
           "reached_fraction": 0.0, "target": None, "base_value": None, "target_value": None, "substeps": [],
           "solves": 0, "total_iterations": 0, "wall_time_s": None, "verification": None, "key_outputs": None,
           "objective": None, "error": None, "settings": opts}
    t0 = time.perf_counter()
    budget = float(spec.get("time_limit_s", 900.0))
    tol = float(spec.get("residual_tol", 1e-6))
    floor = float(spec.get("residual_abs_floor", 1e-8))
    atol = float(spec.get("residual_abs_tol", 1e-10))
    try:
        cfg = load_problem(spec["problem"])
        out["solver"] = cfg.ground_truth
        # base point with the step's apply section (e.g. a swap) run, ready to move the target
        m, _, info = prepare_case(cfg, dict(spec, step="base", step_apply_at_base=True))
        comp, v0, v1 = step_target(m, cfg, spec["track"], spec["step"])
        out.update(target=comp.name, base_value=v0, target_value=v1)
        adapter = get_adapter(cfg.ground_truth)
        if not adapter.available():
            out.update(status="solver_unavailable", error=f"{cfg.ground_truth} is not installed")
            return out
        prime_external_functions(m)  # before any PyNumero use, as in the worker
        good = ModelState.capture(m)
        frac, h = 0.0, 1.0 / opts["initial_substeps"]
        ver = None
        while frac < 1.0 - 1e-12:
            remaining = budget - (time.perf_counter() - t0)
            if out["solves"] >= opts["max_solves"] or remaining <= 1.0:
                break
            trial = min(1.0, frac + h)
            set_target(comp, v0 + (v1 - v0) * trial)
            log_path = case_dir / f"continuation_{out['solves']:03d}.log"
            outcome = adapter.solve(m, str(log_path), remaining)
            log = read_ipopt_log(log_path)
            out["solves"] += 1
            out["total_iterations"] += log.iterations or 0
            try:
                ver = verify_solution(m, tol=tol, abs_floor=floor, abs_tol=atol)
                ok = log.status in ("optimal", "acceptable") and ver["passed"] and not outcome.exception
            except Exception:
                ok = False
            out["substeps"].append({"fraction": trial, "value": v0 + (v1 - v0) * trial, "status": log.status,
                                    "iterations": log.iterations, "verified": ok})
            if ok:
                frac = trial
                out["reached_fraction"] = frac
                good = ModelState.capture(m)
                h = min(h * opts["grow"], 1.0 - frac) if frac < 1.0 else h
            else:
                good.restore(m)
                h /= 2
                if h < opts["min_fraction"]:  # only a failed solve gives up; clipping to the end doesn't
                    break
        out["status"] = "feasible" if frac >= 1.0 - 1e-12 else "not_reached"
        if out["status"] == "feasible":
            out["verification"] = ver
            out["key_outputs"] = key_outputs(m, cfg)
            out["objective"] = objective_value(m)
    except Exception:
        out.update(status="error", error=traceback.format_exc())
    out["wall_time_s"] = time.perf_counter() - t0
    return out
