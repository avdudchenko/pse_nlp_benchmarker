"""``ipopt-watertap``: the ground truth (PLAN.md section 4).

WaterTAP's own ``get_solver()``, used unmodified. The only options added are the
benchmark's instrumentation (log file, ``print_user_options``, time limit).
"""

from __future__ import annotations

import traceback

from .base import SolveOutcome, SolverAdapter, ipopt_instrumentation


class IpoptWaterTAP(SolverAdapter):
    id = "ipopt-watertap"
    description = "WaterTAP get_solver(): legacy Pyomo ipopt, user-scaling + Jacobian constraint scaling (ground truth)"

    def available(self) -> bool:
        try:
            import watertap.core.solvers  # noqa: F401
        except ImportError:
            return False
        return True

    def solve(self, model, log_path, time_limit_s):
        from watertap.core.solvers import get_solver

        options, time_opt = ipopt_instrumentation(log_path, time_limit_s)
        out = SolveOutcome(requested_options=dict(options), time_limit_option=time_opt,
                           scaling_mode="user-scaling+jacobian")
        try:
            results = get_solver(options=options).solve(model)
            out.termination = str(results.solver.termination_condition)
        except Exception:
            out.exception = traceback.format_exc()
        return out
