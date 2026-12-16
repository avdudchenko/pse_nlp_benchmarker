#################################################################################
# Ported from multiperiod_ccro_analysis/utils/ipoptv2.py (A. V. Dudchenko), which
# carries the following notice:
#
# WaterTAP Copyright (c) 2020-2024, The Regents of the University of California,
# through Lawrence Berkeley National Laboratory, Oak Ridge National Laboratory,
# National Renewable Energy Laboratory, and National Energy Technology
# Laboratory (subject to receipt of any required approvals from the U.S. Dept.
# of Energy). All rights reserved.
#
# Please see the files COPYRIGHT.md and LICENSE.md for full copyright and license
# information, respectively. These files are also available online at the URL
# "https://github.com/watertap-org/watertap/"
#################################################################################
"""v2 solver factory (``ipopt_v2`` / ``pounce_v2``) and the Ipopt v2 adapters.

``get_v2_solver`` follows ``ipoptv2.get_solver`` from multiperiod_ccro_analysis, with
one deliberate change: Pounce's internal retries are set to ``yes`` (the benchmark
measures Pounce with its robustness features on), where the
original turns them off.

Scaling modes:

* ``gradient-based`` (main rows): the NL writer applies the model's scaling_factor
  suffixes (``scale_model=True``), and Ipopt's built-in gradient-based scaling is
  applied on top. It is computed after presolve, so it fits the reduced problem and
  is the same method with and without presolve.
* ``user-jacobian`` (``_wtscale`` rows): ``JacobianScaledSolver`` reproduces
  ipopt-watertap's scaling. Factors are computed on the full model, so this mode
  needs ``linear_presolve=False``.
"""

from __future__ import annotations

import contextlib
import traceback
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name

from .base import SolveOutcome, SolverAdapter, ipopt_instrumentation

# solver names accepted by get_v2_solver -> Pyomo (legacy API) solver they build
SOLVERS = {"ipopt_v2": "ipopt_v2", "pounce": "pounce_v2"}

# pounce options that re-solve a failed problem internally (pounce 0.19)
POUNCE_RETRY_OPTIONS = (
    "mu_strategy_fallback",
    "infeasibility_mu_strategy_retry",
    "infeasibility_perturbed_start_retry",
    "dual_divergence_retry",
)

SCALING_MODES = ("user-jacobian", "gradient-based")


def jacobian_constraint_scaling(nlp, max_grad=100, min_scale=1e-8):
    """Scaling factors for the constraints of ``nlp`` that have none.

    The ipopt-watertap rule (and Ipopt's gradient-based rule): a constraint without a
    scaling factor whose largest Jacobian entry, after variable scaling, exceeds
    ``max_grad`` gets ``max(min_scale, max_grad / that entry)``, and 1 otherwise.
    Constraints that already have a factor keep it. Evaluated at the current point.

    Returns:
        list of (ConstraintData, factor) for the constraints without a factor.
    """
    from idaes.core.util.scaling import get_scaling_factor

    cons = nlp.get_pyomo_constraints()
    var_scale = np.array([get_scaling_factor(v, default=1) for v in nlp.get_pyomo_variables()])
    jac = abs(nlp.evaluate_jacobian().tocsr().multiply(1 / var_scale[None, :]))
    row_max = np.asarray(jac.max(axis=1).todense()).ravel()
    factors = []
    for c, mg in zip(cons, row_max):
        if get_scaling_factor(c) is None:
            factors.append((c, max(min_scale, max_grad / mg) if mg > max_grad else 1))
    return factors


class JacobianScaledSolver:
    """Wrap a solver so each solve scales the model the way ipopt-watertap does.

    Before each solve, constraints without a scaling factor get one from
    ``jacobian_constraint_scaling`` at the starting point. The solve then runs with
    ``nlp_scaling_method=user-scaling`` on the model's scaling_factor suffixes, and the
    added factors are removed afterwards.
    """

    def __init__(self, solver):
        self._solver = solver

    def __getattr__(self, attr):
        return getattr(self._solver, attr)

    def solve(self, blk, *args, **kwds):
        options = dict(self._solver.options)
        with watertap_jacobian_scaling(
            blk,
            max_grad=options.get("nlp_scaling_max_gradient", 100),
            min_scale=options.get("nlp_scaling_min_value", 1e-8),
        ):
            return self._solver.solve(blk, *args, **kwds)


@contextlib.contextmanager
def watertap_jacobian_scaling(blk, max_grad=100, min_scale=1e-8):
    """Within the block, constraints without a scaling factor carry the
    ipopt-watertap Jacobian factor, computed at the current point. The added
    factors are removed on exit. Usable with any solver that reads scaling_factor
    suffixes (``nlp_scaling_method=user-scaling``)."""
    from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP
    from idaes.core.util.scaling import set_scaling_factor, unset_scaling_factor

    dummy = None
    if next(blk.component_data_objects(pyo.Objective, active=True), None) is None:
        dummy = pyo.Objective(expr=0)  # PyomoNLP needs an objective
        blk.add_component(unique_component_name(blk, "objective"), dummy)
    added = []
    try:
        for c, factor in jacobian_constraint_scaling(PyomoNLP(blk), max_grad=max_grad, min_scale=min_scale):
            set_scaling_factor(c, factor)
            added.append(c)
        if dummy is not None:
            blk.del_component(dummy)
            dummy = None
        yield added
    finally:
        for c in added:
            unset_scaling_factor(c)
        if dummy is not None:
            blk.del_component(dummy)


def v2_defaults(solver: str, solver_options: dict, writer_config: dict, scaling: str = "gradient-based"):
    """Fill in the benchmark defaults for an ``ipopt_v2`` / ``pounce`` solve, in place.

    Defaults (only where the caller has not set them):
    ``tol``, ``constr_viol_tol``, ``acceptable_constr_viol_tol`` = 1e-8;
    ``bound_relax_factor`` = 0; ``honor_original_bounds`` = "no"; ``max_iter`` = 3000;
    ``linear_solver`` = "ma27" (ipopt) or "feral" (pounce); writer
    ``linear_presolve`` = True and ``skip_trivial_constraints`` = True. Pounce retry
    options default to "yes". ``nlp_scaling_method`` and ``scale_model`` follow
    ``scaling``.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {sorted(SOLVERS)}, got {solver!r}")
    if scaling not in SCALING_MODES:
        raise ValueError(f"scaling must be one of {SCALING_MODES}, got {scaling!r}")
    pyomo_name = SOLVERS[solver]
    user_jacobian = scaling == "user-jacobian"
    solver_options["nlp_scaling_method"] = "user-scaling" if user_jacobian else "gradient-based"
    solver_options.setdefault("tol", 1e-08)
    solver_options.setdefault("constr_viol_tol", 1e-08)
    solver_options.setdefault("acceptable_constr_viol_tol", 1e-08)
    solver_options.setdefault("bound_relax_factor", 0.0)
    solver_options.setdefault("honor_original_bounds", "no")
    solver_options.setdefault("linear_solver", "feral" if pyomo_name == "pounce_v2" else "ma27")
    solver_options.setdefault("max_iter", 3000)
    if pyomo_name == "pounce_v2":
        for option in POUNCE_RETRY_OPTIONS:
            solver_options.setdefault(option, "yes")

    # user-scaling reads the suffixes, so the writer must not also apply them
    writer_config["scale_model"] = not user_jacobian
    writer_config.setdefault("linear_presolve", True)
    writer_config.setdefault("skip_trivial_constraints", True)
    if user_jacobian and writer_config["linear_presolve"]:
        raise ValueError("user-jacobian scaling requires linear_presolve=False")
    return solver_options, writer_config


def get_v2_solver(solver="ipopt_v2", solver_options=None, writer_config=None, scaling="gradient-based"):
    """Return an ``ipopt_v2`` or ``pounce_v2`` solver (legacy API) with the benchmark
    defaults from :func:`v2_defaults`. The passed dictionaries are updated in place,
    so the caller can record exactly what was used."""
    solver_options = {} if solver_options is None else solver_options
    writer_config = {} if writer_config is None else writer_config
    v2_defaults(solver, solver_options, writer_config, scaling)
    pyomo_name = SOLVERS[solver]
    user_jacobian = scaling == "user-jacobian"
    if pyomo_name == "pounce_v2":
        import pyomo_pounce  # noqa: F401  (registers pounce_v2 with the SolverFactory)

    from idaes.core.solvers import get_solver as idaes_get_solver

    solver_obj = idaes_get_solver(solver=pyomo_name, solver_options=solver_options, writer_config=writer_config)
    return JacobianScaledSolver(solver_obj) if user_jacobian else solver_obj


class IpoptV2(SolverAdapter):
    """``ipopt_v2`` through the v2 factory, for one (presolve, scaling) combination."""

    def __init__(self, id: str, presolve: bool, scaling: str, description: str, options: dict | None = None):
        self.id = id
        self.presolve = presolve
        self.scaling = scaling
        self.description = description
        self.options = dict(options or {})  # extra solver options (options variants, tests)

    def with_options(self, id, options, description):
        return IpoptV2(id, presolve=self.presolve, scaling=self.scaling, description=description,
                       options={**self.options, **options})

    def solve(self, model, log_path, time_limit_s):
        options, time_opt = ipopt_instrumentation(log_path, time_limit_s)
        options = {**self.options, **options}
        writer_config = {"linear_presolve": self.presolve}
        out = SolveOutcome(time_limit_option=time_opt, scaling_mode=self.scaling)
        try:
            solver = get_v2_solver(
                "ipopt_v2", solver_options=options, writer_config=writer_config, scaling=self.scaling
            )
            out.requested_options = dict(options)
            out.writer_config = dict(writer_config)
            results = solver.solve(model)
            out.termination = str(results.solver.termination_condition)
        except Exception as exc:
            out.requested_options = out.requested_options or dict(options)
            out.writer_config = out.writer_config or dict(writer_config)
            out.exception = traceback.format_exc()
            log = Path(log_path)
            if (self.presolve and type(exc).__name__ == "NoSolutionError"
                    and (not log.exists() or log.stat().st_size == 0)):
                # Ipopt never ran: the NL writer's linear presolve proved the constraints
                # infeasible, and the legacy wrapper raises on loading the missing solution
                out.termination = "provenInfeasible"
        return out


#: the (presolve, scaling) variants of every ipopt_v2 family: id suffix -> settings
_V2_VARIANTS = {
    "": (False, "gradient-based", "Ipopt gradient-based scaling, presolve off"),
    "_presolve": (True, "gradient-based", "Ipopt gradient-based scaling, linear presolve on"),
    "_wtscale": (False, "user-jacobian", "WaterTAP Jacobian scaling (user-jacobian), presolve off"),
}

#: linear solvers shipped in the idaes-ext Ipopt (3.13.2) besides the default MA27.
#: MA77 and MA86 are listed by Ipopt but not compiled in; Pardiso and WSMP are absent.
LINEAR_SOLVERS = ("ma57", "ma97", "mumps")

ADAPTERS = [
    IpoptV2(f"ipopt_v2{suffix}", presolve=pre, scaling=sc, description=f"ipopt_v2 (MA27), {desc}")
    for suffix, (pre, sc, desc) in _V2_VARIANTS.items()
] + [
    IpoptV2(f"ipopt_v2_{ls}{suffix}", presolve=pre, scaling=sc, options={"linear_solver": ls},
            description=f"ipopt_v2 with {ls.upper()}, {desc}")
    for ls in LINEAR_SOLVERS
    for suffix, (pre, sc, desc) in _V2_VARIANTS.items()
]
