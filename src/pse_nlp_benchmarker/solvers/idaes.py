"""``ipopt-idaes``: IDAES's default solver as it ships (PLAN.md section 4, M10).

``idaes.core.solvers.get_solver()`` with no arguments, used unmodified. In IDAES 2.13 that
is the legacy Pyomo ``ipopt`` interface with IDAES's configured defaults
(``nlp_scaling_method=gradient-based``, ``tol=1e-6``, ``max_iter=200``); everything else
is Ipopt's own default (``constr_viol_tol=1e-4``, MA27). The only options added are the
benchmark's instrumentation (log file, ``print_user_options``, time limit).

It is the ground truth for the IDAES example flowsheets, which are solved with exactly
this upstream. Its options are deliberately not aligned with the other configs: the
point is to measure IDAES as users get it. If IDAES changes its defaults, the options
check flags the change.
"""

from __future__ import annotations

import traceback

from .base import SolveOutcome, SolverAdapter, ipopt_instrumentation


class IpoptIDAES(SolverAdapter):
    id = "ipopt-idaes"
    description = "IDAES get_solver() as shipped: legacy Pyomo ipopt, gradient-based scaling, tol 1e-6, max_iter 200"

    def solve(self, model, log_path, time_limit_s):
        from idaes.core.solvers import get_solver

        options, time_opt = ipopt_instrumentation(log_path, time_limit_s)
        out = SolveOutcome(requested_options=dict(options), time_limit_option=time_opt, scaling_mode="gradient-based")
        try:
            results = get_solver(solver_options=options).solve(model)
            out.termination = str(results.solver.termination_condition)
        except Exception:
            out.exception = traceback.format_exc()
        return out
