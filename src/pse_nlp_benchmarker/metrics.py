"""Independent solution verification.

After the solution is loaded, constraint residuals and bound violations are measured
on the *unscaled* model, so the benchmark doesn't rely on the solver's own claim of
success.

Relative measures:

* **Constraint i:** ``viol_i / max(abs_floor, |finite bound_i|, max_j |J_ij * x_j|)``.
  The denominator estimates the size of the constraint's terms from the linearization
  at the solution, so the check works at the constraint's own magnitude:

  - a 1e-3 Pa residual on a 1e5 Pa pressure balance counts as small;
  - a 6e-9 residual on an equation whose terms are ~1e-10 counts as large.

  ``abs_floor`` (default 1e-8) only protects constraints whose terms are all ~0.
* **Absolute tolerance:** a violation at or below ``abs_tol`` (default 1e-10) counts
  as zero before the relative measure is taken. Without it, constraints on trace
  quantities (e.g. suspended solids in RO permeate, terms ~0) turned 1e-13 noise into
  a "large" relative residual against the 1e-8 floor. Ipopt v2 and Pounce solutions
  of seawater RO failed verification that way in the first CI run, depending only on
  whether the solve stopped after 7 or 8 iterations. Genuine violations are far above
  it: the false Uno point on GAC violates ``eq_number_bi`` by 6.4e-9.
  An earlier version used a floor of 1, which made the check absolute for
  small-magnitude equations. M3 found a filterSQP point on GAC that violated
  ``eq_number_bi`` by 6e-9 against terms far smaller than that, and the floor of 1
  let it pass.
* **Scaled residual** (second test for constraint i):
  ``viol_i / max_j |J_ij / s_j|``, with ``s_j`` the variable's IDAES scaling factor
  (default 1). This is the residual in the model's own scaled variables: about how far,
  in scaled units, the most influential free variable would have to move to remove it.
  It ignores how the row itself is scaled, so it works the same with suffix scaling and
  with the older ``constraint_scaling_transform``.
* **Pass rule per constraint:** the smaller of the two measures counts
  (``max_residual``). The scaled test covers trace streams. On MVC square, a
  5e-9 kg/s residual on a water-flow equality whose terms are ~0 is 0.5 relative, but
  5e-9 scaled, because those flows have scaling factor 1. The relative test covers
  poorly scaled models with large values. A genuine violation fails both. The false
  Uno point on GAC violates ``eq_number_bi`` by 6.4e-9: 0.36 relative to its ~1.8e-8
  terms and about 2 scaled, because the model scales the diffusivities by 1e5-1e14.
  A model with no scaling factors at all gets an absolute check at ``tol`` from the
  scaled test, so the relative test then decides only for large-valued rows.
* **Variable j:** ``viol_j / max(1, |bound_j|)``.
* **Near bounds** (``n_near_bounds``, diagnostic only): free variables that Ipopt's
  default bound push would move at this point. A variable is moved when it lies closer
  to a bound than ``min(push * max(1, |bound|), frac * (upper - lower))``, with Ipopt's
  defaults ``push = frac = 1e-2``. Counted at the start of a solve, it says how exposed
  the starting point is to the push.

PyNumero (``PyomoNLP``) evaluates everything in one vectorized pass. If it is
unavailable (e.g. CI without the IDAES binaries), the code falls back to a
per-constraint Pyomo evaluation, which has no Jacobian. It uses
``max(1, |bound|)`` as the denominator, has no scaled test, and reports
``method="pyomo"``.
"""

from __future__ import annotations

import math

import numpy as np
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name

DEFAULT_TOL = 1e-6
DEFAULT_ABS_FLOOR = 1e-8
DEFAULT_ABS_TOL = 1e-10


DEFAULT_BOUND_PUSH = 1e-2  # Ipopt's bound_push and bound_frac defaults


def _finite_or_zero(a):
    return np.where(np.isfinite(a), np.abs(a), 0.0)


def near_bounds(x, xl, xu, push: float = DEFAULT_BOUND_PUSH, frac: float = DEFAULT_BOUND_PUSH) -> int:
    """Number of entries of ``x`` that Ipopt's bound push would move (see module docstring).
    Infinite bounds count as absent; values already outside a bound count as near it."""
    x, xl, xu = (np.asarray(a, dtype=float) for a in (x, xl, xu))
    if not len(x):
        return 0
    has_l, has_u = np.isfinite(xl), np.isfinite(xu)
    both = has_l & has_u
    with np.errstate(invalid="ignore"):
        width = np.where(both, xu - xl, np.inf)
        dl = np.minimum(push * np.maximum(1.0, np.abs(np.where(has_l, xl, 0.0))), frac * width)
        du = np.minimum(push * np.maximum(1.0, np.abs(np.where(has_u, xu, 0.0))), frac * width)
        low = has_l & (x < xl + dl)
        high = has_u & (x > xu - du)
    return int(np.count_nonzero((low | high) & np.isfinite(x)))


def _variable_scaling(variables) -> np.ndarray:
    try:
        from idaes.core.util.scaling import get_scaling_factor
    except ImportError:  # pragma: no cover - idaes is a dependency of every benchmark problem
        return np.ones(len(variables))
    return np.array([abs(get_scaling_factor(v, default=1) or 1.0) for v in variables], dtype=float)


def prime_external_functions(m) -> int:
    """Evaluate the model's constraints once in Python if it calls external functions.

    Changes no values. Returns the number of constraints evaluated (0 if the model has
    no ``ExternalFunction`` or was primed already).

    Why: on Windows, the IDAES Helmholtz library (IAPWS-95 water, including its
    thermal conductivity and viscosity) misbehaves when its first call in a process
    comes through PyNumero's ASL. It prints "Data file not found: h2o_parameters.json",
    returns wrong values or fails with Windows error 0xc0000028, and Pyomo's own
    evaluation is wrong afterwards too (a false residual of 1318 on the subcritical
    boiler's ``hconv_lo_eqn`` at a converged point; found 2026-12-04, M10). Once the
    library has been called through Pyomo in the process, both evaluate correctly. A
    worker restoring a stored state otherwise makes its first call through PyNumero:
    in verification, in the ``_wtscale`` Jacobian scaling, or in Uno's in-process
    evaluation.
    """
    from pyomo.core.base.external import ExternalFunction

    if getattr(m, "_pse_externals_primed", False):
        return 0
    if next(m.component_objects(ExternalFunction, descend_into=True), None) is None:
        return 0
    n = 0
    for c in m.component_data_objects(pyo.Constraint, active=True, descend_into=True):
        try:
            pyo.value(c.body, exception=False)
        except Exception:  # an expression that can't be evaluated at this point
            pass
        n += 1
    m._pse_externals_primed = True
    return n


def _verify_pynumero(m, abs_floor: float = DEFAULT_ABS_FLOOR, abs_tol: float = DEFAULT_ABS_TOL) -> dict:
    from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP

    dummy = None
    if next(m.component_data_objects(pyo.Objective, active=True), None) is None:
        dummy = pyo.Objective(expr=0)
        m.add_component(unique_component_name(m, "_verify_objective"), dummy)
    try:
        nlp = PyomoNLP(m)
        x = nlp.get_primals()
        xl, xu = nlp.primals_lb(), nlp.primals_ub()
        out = {"method": "pynumero", "n_vars": int(nlp.n_primals()), "n_cons": int(nlp.n_constraints())}
        if nlp.n_constraints():
            g = nlp.evaluate_constraints()
            gl, gu = nlp.constraints_lb(), nlp.constraints_ub()
            viol = np.maximum(np.maximum(gl - g, g - gu), 0.0)
            viol = np.where(np.isnan(g), np.inf, viol)
            jac = nlp.evaluate_jacobian().tocoo()
            out["nnz_jac"] = int(jac.nnz)
            term = np.zeros(nlp.n_constraints())
            np.maximum.at(term, jac.row, np.abs(jac.data * x[jac.col]))
            denom = np.maximum.reduce([np.full_like(g, abs_floor), _finite_or_zero(gl), _finite_or_zero(gu), term])
            eff_viol = np.where(viol <= abs_tol, 0.0, viol)
            rel = eff_viol / denom
            # residual in scaled variables: viol / max_j |J_ij / s_j| (inf if no free variable)
            s = _variable_scaling(nlp.get_pyomo_variables())
            grad = np.zeros(nlp.n_constraints())
            np.maximum.at(grad, jac.row, np.abs(jac.data / s[jac.col]))
            with np.errstate(divide="ignore", invalid="ignore"):
                scaled = np.where(eff_viol == 0.0, 0.0, np.where(grad > 0, eff_viol / grad, np.inf))
            best = np.minimum(rel, scaled)
            i = int(np.argmax(best))
            cons = nlp.get_pyomo_constraints()
            out.update(
                max_abs_residual=float(np.max(viol)),
                max_rel_residual=float(np.max(rel)),
                max_scaled_residual=float(np.max(scaled)),
                max_residual=float(best[i]),
                worst_constraint=cons[i].name,
                worst_constraint_abs_residual=float(viol[i]),
                worst_constraint_scale=float(denom[i]),
                worst_constraint_rel_residual=float(rel[i]),
                worst_constraint_scaled_residual=float(scaled[i]),
                abs_floor=abs_floor,
                abs_tol=abs_tol,
            )
        else:
            out.update(nnz_jac=0, max_abs_residual=0.0, max_rel_residual=0.0, max_scaled_residual=0.0,
                       max_residual=0.0, worst_constraint=None)
        out["n_near_bounds"] = near_bounds(x, xl, xu)
        bviol = np.maximum(np.maximum(xl - x, x - xu), 0.0)
        bden = np.maximum.reduce([np.ones_like(x), _finite_or_zero(xl), _finite_or_zero(xu)])
        brel = np.where(bviol <= abs_tol, 0.0, bviol) / bden if len(x) else np.zeros(0)
        if len(x):
            j = int(np.argmax(brel))
            out.update(max_bound_violation=float(brel[j]),
                       worst_variable=nlp.get_pyomo_variables()[j].name if brel[j] > 0 else None)
        else:
            out.update(max_bound_violation=0.0, worst_variable=None)
        return out
    finally:
        if dummy is not None:
            m.del_component(dummy)


def _verify_pyomo(m, abs_tol: float = DEFAULT_ABS_TOL) -> dict:
    max_abs = max_rel = 0.0
    worst = None
    n_cons = 0
    for c in m.component_data_objects(pyo.Constraint, active=True, descend_into=True):
        n_cons += 1
        try:
            body = pyo.value(c.body, exception=False)
        except (ArithmeticError, ValueError):   # e.g. 1/x at x == 0: undefined at this point
            body = None
        lb = pyo.value(c.lower, exception=False) if c.has_lb() else None
        ub = pyo.value(c.upper, exception=False) if c.has_ub() else None
        if body is None or (isinstance(body, float) and math.isnan(body)):
            viol, ref = math.inf, 1.0
        else:
            viol = max((lb - body) if lb is not None else 0.0, (body - ub) if ub is not None else 0.0, 0.0)
            ref = max(1.0, abs(lb) if lb is not None else 0.0, abs(ub) if ub is not None else 0.0)
        eff = 0.0 if viol <= abs_tol else viol
        if eff / ref > max_rel:
            max_rel, worst = eff / ref, c.name
        max_abs = max(max_abs, viol)
    max_b, worst_v, n_vars = 0.0, None, 0
    xs, lbs, ubs = [], [], []
    for v in m.component_data_objects(pyo.Var, descend_into=True):
        if v.fixed:
            continue
        n_vars += 1
        if v.value is None:
            continue
        xs.append(v.value)
        lbs.append(v.lb if v.lb is not None else -math.inf)
        ubs.append(v.ub if v.ub is not None else math.inf)
        viol = max((v.lb - v.value) if v.lb is not None else 0.0, (v.value - v.ub) if v.ub is not None else 0.0, 0.0)
        ref = max(1.0, abs(v.lb) if v.lb is not None else 0.0, abs(v.ub) if v.ub is not None else 0.0)
        eff = 0.0 if viol <= abs_tol else viol
        if eff / ref > max_b:
            max_b, worst_v = eff / ref, v.name
    return {
        "method": "pyomo",
        "n_vars": n_vars,
        "n_cons": n_cons,
        "nnz_jac": None,
        "max_abs_residual": max_abs,
        "max_rel_residual": max_rel,
        "max_residual": max_rel,
        "worst_constraint": worst,
        "max_bound_violation": max_b,
        "worst_variable": worst_v,
        "n_near_bounds": near_bounds(xs, lbs, ubs),
    }


def verify_solution(m, tol: float = DEFAULT_TOL, method: str = "auto", abs_floor: float = DEFAULT_ABS_FLOOR,
                    abs_tol: float = DEFAULT_ABS_TOL) -> dict:
    """Measure residuals and bound violations at the model's current point.

    Returns a dict with the measures above, plus ``tol`` and ``passed``
    (``max_residual <= tol and max_bound_violation <= tol``; ``max_residual`` is the
    largest per-constraint minimum of the relative and scaled residuals).
    """
    result = None
    prime_external_functions(m)
    if method in ("auto", "pynumero"):
        try:
            from pyomo.contrib.pynumero.asl import AmplInterface

            if AmplInterface.available():
                result = _verify_pynumero(m, abs_floor=abs_floor, abs_tol=abs_tol)
            elif method == "pynumero":
                raise RuntimeError("PyNumero ASL interface not available")
        except Exception as err:
            if method == "pynumero":
                raise
            result = None
            fallback_reason = repr(err)
    if result is None:
        result = _verify_pyomo(m, abs_tol=abs_tol)
        if method == "auto" and "fallback_reason" in locals():
            result["fallback_reason"] = fallback_reason
    result["tol"] = tol
    result["passed"] = bool(
        result["max_residual"] <= tol and result["max_bound_violation"] <= tol
    )
    return result


def objective_value(m):
    objs = list(m.component_data_objects(pyo.Objective, active=True))
    if len(objs) != 1:
        return None
    try:
        return float(pyo.value(objs[0]))
    except Exception:
        return None
