"""Uno adapters (PLAN.md section 4): Ipopt-like and filterSQP-like presets, each with
presolve off and on, plus WaterTAP-Jacobian-scaled variants.

How a solve runs:

1. **Write the problem.** Pyomo's NL writer writes the ``.nl`` file with the same
   ``writer_config`` as the v2 rows (``scale_model``, ``linear_presolve``,
   ``skip_trivial_constraints``). Uno therefore sees the identical scaled, presolved
   problem that Ipopt v2 and Pounce see.
2. **Evaluate it.** PyNumero's ``AmplNLP`` reads that ``.nl`` file and evaluates the
   objective, constraints, Jacobian and Hessian through the ASL, so the derivatives are
   the same ones the AMPL-interface solvers get. AMPL external functions are passed
   through ``AMPLFUNC``.
3. **Solve.** ``unopy`` (Uno's Python bindings) drives Uno with callbacks into
   ``AmplNLP``. No ``uno_ampl`` executable is needed; the PyPI wheel ships
   ``libuno``. ``AmplNLP`` presents every problem as a minimization, so maximization
   objectives arrive already negated.
4. **Load the solution.** The primal solution, in ``.nl`` column order, is loaded
   back through Pyomo's ``ASLSolFileSolutionLoader``. That is the loader ``ipopt_v2``
   uses, and it undoes the variable scaling and back-substitutes presolve-eliminated
   variables.

Scaling:

* **Main rows** use Uno's own gradient-based function scaling
  (``use_function_scaling``, with ``function_scaling_threshold`` = 100 and
  ``function_scaling_lower_bound`` = 1e-8, the same values as Ipopt's
  ``nlp_scaling_max_gradient`` and ``nlp_scaling_min_value``), on top of
  ``scale_model=True``.
* **``_wtscale`` rows** compute the WaterTAP Jacobian constraint factors on the full
  model, write them into the ``.nl`` file with ``scale_model=True``, and turn
  ``use_function_scaling`` off. Presolve is off, because the factors fit only the
  full model.

Linear solver: the wheel's bundled default (MUMPS), which is not set explicitly.
"""

from __future__ import annotations

import contextlib
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np

from .base import SolveOutcome, SolverAdapter
from .ipopt_v2 import watertap_jacobian_scaling

TOLERANCES = {"primal_tolerance": 1e-8, "dual_tolerance": 1e-8}
FUNCTION_SCALING = {"use_function_scaling": True, "function_scaling_threshold": 100.0,
                    "function_scaling_lower_bound": 1e-8}


def write_nl(model, base: str, writer_config: dict):
    """Write ``base.nl/.row/.col`` with Pyomo's NL writer. Returns the NLWriterInfo."""
    from pyomo.repn.plugins.nl_writer import NLWriter

    with (
        open(base + ".nl", "w", newline="\n", encoding="utf-8") as nl,
        open(base + ".row", "w", encoding="utf-8") as row,
        open(base + ".col", "w", encoding="utf-8") as col,
    ):
        return NLWriter().write(model, nl, row, col, symbolic_solver_labels=True, **writer_config)


# Uno (optimization status, solution status) -> benchmark status.
# unopy's module constants (unopy.SUCCESS, ...) are plain ints, while Result carries
# OptimizationStatus / SolutionStatus enums, so compare integer values.
def _code(x) -> int:
    return int(getattr(x, "value", x))


def uno_status(result) -> str:
    import unopy

    opt = _code(result.optimization_status)
    sol = _code(result.solution_status)
    if opt == unopy.ITERATION_LIMIT:
        return "max_iter"
    if opt == unopy.TIME_LIMIT:
        return "time_limit"
    if opt != unopy.SUCCESS:
        return "solver_error"
    if sol == unopy.FEASIBLE_KKT_POINT:
        return "optimal"
    if sol == unopy.FEASIBLE_SMALL_STEP:
        return "acceptable"
    if sol in (unopy.INFEASIBLE_STATIONARY_POINT, unopy.INFEASIBLE_SMALL_STEP):
        return "infeasible"
    return "solver_error"  # FJ point, unbounded, diverging, not optimal


_LOG_VERSION = re.compile(r"^Uno (\d+\.\d+\.\d+) \((.*)\)\s*$", re.M)
_LOG_LINEAR = re.compile(r"^Running (\w+) v?([\w.]+)", re.M)


def parse_uno_log(path) -> dict:
    """Uno version, method description and linear solver from the log."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    out = {}
    m = _LOG_VERSION.search(text)
    if m:
        out["version"], out["method"] = m.group(1), m.group(2)
    # every "Running <solver> v<version>" line: the linear solver for barrier presets
    # (MUMPS) and/or the QP/LP subproblem solver for SQP presets (e.g. BQPD, HiGHS)
    running = []
    for name, ver in _LOG_LINEAR.findall(text):
        if (name, ver) not in running:
            running.append((name, ver))
    if running:
        out["subproblem_solvers"] = [f"{n} {v}" for n, v in running]
        lin = next(((n, v) for n, v in running if n.upper() in ("MUMPS", "MA27", "MA57", "MA97", "SPRAL")), None)
        if lin:
            out["linear_solver"], out["linear_solver_version"] = lin
    return out


@contextlib.contextmanager
def _objective_for_square(model):
    """PyNumero's AmplNLP needs an objective (its .row-file name mapping assumes one),
    so a square problem gets a constant zero objective while the .nl file is
    written. That leaves the problem itself unchanged: Uno solves the feasibility
    problem, as Ipopt does with no objective."""
    import pyomo.environ as pyo
    from pyomo.common.modeling import unique_component_name

    if next(model.component_data_objects(pyo.Objective, active=True), None) is not None:
        yield None
        return
    dummy = pyo.Objective(expr=0.0)
    model.add_component(unique_component_name(model, "_square_objective"), dummy)
    try:
        yield dummy
    finally:
        model.del_component(dummy)


def _name(x) -> str:
    return getattr(x, "name", None) or str(x)


class UnoAdapter(SolverAdapter):
    """One Uno configuration (preset x presolve x scaling)."""

    log_family = "report"  # results come from the unopy Result, not a parsed log

    def __init__(self, id: str, preset: str, presolve: bool, scaling: str, description: str,
                 options: dict | None = None):
        self.id = id
        self.preset = preset
        self.presolve = presolve
        self.scaling = scaling
        self.description = description
        self.options = dict(options or {})

    def available(self) -> bool:
        try:
            import unopy  # noqa: F401
            from pyomo.contrib.pynumero.asl import AmplInterface
        except ImportError:
            return False
        return AmplInterface.available()

    def requested(self, time_limit_s: float) -> dict:
        opts = {"preset": self.preset, **TOLERANCES, "max_iterations": 3000, "time_limit": float(time_limit_s),
                "logger": "INFO"}
        if self.scaling == "gradient-based":
            opts.update(FUNCTION_SCALING)
        else:
            opts["use_function_scaling"] = False
        opts.update(self.options)
        return opts

    def solve(self, model, log_path, time_limit_s):
        import unopy
        from pyomo.contrib.pynumero.interfaces.ampl_nlp import AmplNLP
        from pyomo.contrib.solver.solvers.asl_sol_reader import ASLSolFileData, ASLSolFileSolutionLoader

        options = self.requested(time_limit_s)
        writer_config = {"scale_model": True, "linear_presolve": self.presolve, "skip_trivial_constraints": True}
        out = SolveOutcome(requested_options=dict(options), writer_config=dict(writer_config),
                           scaling_mode=self.scaling, time_limit_option="time_limit")
        base = str(Path(log_path).with_name("problem"))
        t0 = time.perf_counter()
        try:
            scaling_ctx = watertap_jacobian_scaling(model) if self.scaling == "user-jacobian" else contextlib.nullcontext()
            with scaling_ctx, _objective_for_square(model):
                info = write_nl(model, base, writer_config)
            if not info.variables:
                out.termination = "optimal" if info.eliminated_vars else "emptyModel"
                ASLSolFileSolutionLoader(ASLSolFileData(), info, model).load_vars()
                out.report = {"status": "optimal" if info.eliminated_vars else "solver_error",
                              "iterations": 0, "message": "all variables eliminated by presolve"}
                return out
            env_amplfunc = os.environ.get("AMPLFUNC")
            if info.external_function_libraries:
                os.environ["AMPLFUNC"] = "\n".join(map(str, info.external_function_libraries))
            try:
                nlp = AmplNLP(base + ".nl", base + ".row", base + ".col")
            finally:
                if info.external_function_libraries:
                    if env_amplfunc is None:
                        os.environ.pop("AMPLFUNC", None)
                    else:
                        os.environ["AMPLFUNC"] = env_amplfunc
            uno_model = self._build_uno_model(nlp, unopy)
            solver = unopy.UnoSolver()
            solver.set_preset(options["preset"])
            for k, v in options.items():
                if k != "preset":
                    solver.set_option(k, v)
            with open(log_path, "w", encoding="utf-8", errors="replace") as log:
                solver.set_logger_stream(log)
                result = solver.optimize(uno_model)
            status = uno_status(result)
            out.termination = status
            sol = ASLSolFileData()
            sol.primals = list(np.asarray(result.primal_solution, dtype=float))
            ASLSolFileSolutionLoader(sol, info, model).load_vars()
            out.report = {
                "status": status,
                "iterations": int(result.number_iterations),
                "solver_time_s": float(result.cpu_time),
                "message": f"{_name(result.optimization_status)} / {_name(result.solution_status)}",
                "optimization_status": _name(result.optimization_status),
                "solution_status": _name(result.solution_status),
                "objective": float(result.solution_objective),
                "primal_feasibility": float(result.solution_primal_feasibility),
                "stationarity": float(result.solution_stationarity),
                "complementarity": float(result.solution_complementarity),
                "evaluations": {
                    "objective": int(result.number_objective_evaluations),
                    "constraints": int(result.number_constraint_evaluations),
                    "jacobian": int(result.number_jacobian_evaluations),
                    "hessian": int(result.number_hessian_evaluations),
                },
                "subproblems_solved": int(result.number_subproblems_solved),
                "n_vars_nl": int(nlp.n_primals()),
                "n_cons_nl": int(nlp.n_constraints()),
                "eliminated_vars": len(info.eliminated_vars or []),
                "solver_info": {"name": "uno", "version": _uno_version(), "preset": options["preset"],
                                **parse_uno_log(log_path)},
            }
        except Exception:
            out.exception = traceback.format_exc()
        finally:
            for ext in (".nl", ".row", ".col"):
                Path(base + ext).unlink(missing_ok=True)
        if out.report is not None:
            out.report.setdefault("wall_time_internal_s", time.perf_counter() - t0)
        return out

    @staticmethod
    def _build_uno_model(nlp, unopy):
        n, m = nlp.n_primals(), nlp.n_constraints()
        model = unopy.Model("pyomo", n, np.asarray(nlp.primals_lb(), float), np.asarray(nlp.primals_ub(), float),
                            unopy.ZERO_BASED_INDEXING)

        def set_x(x):
            nlp.set_primals(np.asarray(x, dtype=float))

        def f(x):
            set_x(x)
            return float(nlp.evaluate_objective())

        def grad(x, out):
            set_x(x)
            out[:] = nlp.evaluate_grad_objective()

        model.set_objective(unopy.MINIMIZE, f, grad)  # AmplNLP always presents a minimization
        if m:
            jac0 = nlp.evaluate_jacobian().tocoo()
            jrows, jcols = jac0.row.astype(np.int64), jac0.col.astype(np.int64)

            def g(x, out):
                set_x(x)
                out[:] = nlp.evaluate_constraints()

            def jac(x, out):
                set_x(x)
                out[:] = nlp.evaluate_jacobian().tocoo().data

            model.set_constraints(m, g, np.asarray(nlp.constraints_lb(), float), np.asarray(nlp.constraints_ub(), float),
                                  len(jrows), jrows, jcols, jac)
        hess0 = nlp.evaluate_hessian_lag().tocoo()
        lower = hess0.row >= hess0.col  # keep one triangle whether PyNumero returns one or both
        hrows, hcols = hess0.row[lower].astype(np.int64), hess0.col[lower].astype(np.int64)

        def hess(x, sigma, mult, out):
            set_x(x)
            nlp.set_obj_factor(float(sigma))
            if m:
                nlp.set_duals(np.asarray(mult, dtype=float))
            out[:] = nlp.evaluate_hessian_lag().tocoo().data[lower]

        model.set_lagrangian_hessian(len(hrows), unopy.LOWER_TRIANGLE, hrows, hcols, hess)
        # PyNumero's Lagrangian is sigma*f + y'g, i.e. multipliers enter with a + sign
        model.set_lagrangian_sign_convention(unopy.MULTIPLIER_POSITIVE)
        model.set_initial_primal_iterate(np.asarray(nlp.init_primals(), float))
        return model


def _uno_version() -> str | None:
    try:
        import unopy

        return f"{unopy.VERSION_MAJOR}.{unopy.VERSION_MINOR}.{unopy.VERSION_PATCH}"
    except Exception:
        return None


ADAPTERS = [
    UnoAdapter("uno_ipopt", "ipopt", presolve=False, scaling="gradient-based",
               description="Uno (unopy), Ipopt-like preset, function scaling, presolve off"),
    UnoAdapter("uno_ipopt_presolve", "ipopt", presolve=True, scaling="gradient-based",
               description="Uno (unopy), Ipopt-like preset, function scaling, linear presolve on"),
    UnoAdapter("uno_ipopt_wtscale", "ipopt", presolve=False, scaling="user-jacobian",
               description="Uno (unopy), Ipopt-like preset, WaterTAP Jacobian scaling, presolve off"),
    UnoAdapter("uno_filtersqp", "filtersqp", presolve=False, scaling="gradient-based",
               description="Uno (unopy), filterSQP-like preset, function scaling, presolve off"),
    UnoAdapter("uno_filtersqp_presolve", "filtersqp", presolve=True, scaling="gradient-based",
               description="Uno (unopy), filterSQP-like preset, function scaling, linear presolve on"),
    UnoAdapter("uno_filtersqp_wtscale", "filtersqp", presolve=False, scaling="user-jacobian",
               description="Uno (unopy), filterSQP-like preset, WaterTAP Jacobian scaling, presolve off"),
]
