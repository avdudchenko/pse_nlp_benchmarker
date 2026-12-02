"""Independent solution verification.

After the solution is loaded, constraint residuals and bound violations are measured
on the *unscaled* model, so the benchmark doesn't rely on the solver's own claim of
success (PLAN.md section 6).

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
* **Variable j:** ``viol_j / max(1, |bound_j|)``.

PyNumero (``PyomoNLP``) evaluates everything in one vectorized pass. If it is
unavailable (e.g. CI without the IDAES binaries), the code falls back to a
per-constraint Pyomo evaluation, which has no Jacobian. It uses
``max(1, |bound|)`` as the denominator and reports ``method="pyomo"``.
"""

from __future__ import annotations

import math

import numpy as np
import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name

DEFAULT_TOL = 1e-6
DEFAULT_ABS_FLOOR = 1e-8
DEFAULT_ABS_TOL = 1e-10


def _finite_or_zero(a):
    return np.where(np.isfinite(a), np.abs(a), 0.0)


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
            rel = np.where(viol <= abs_tol, 0.0, viol) / denom
            i = int(np.argmax(rel))
            cons = nlp.get_pyomo_constraints()
            out.update(
                max_abs_residual=float(np.max(viol)),
                max_rel_residual=float(rel[i]),
                worst_constraint=cons[i].name,
                worst_constraint_abs_residual=float(viol[i]),
                worst_constraint_scale=float(denom[i]),
                abs_floor=abs_floor,
                abs_tol=abs_tol,
            )
        else:
            out.update(nnz_jac=0, max_abs_residual=0.0, max_rel_residual=0.0, worst_constraint=None)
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
        body = pyo.value(c.body, exception=False)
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
    for v in m.component_data_objects(pyo.Var, descend_into=True):
        if v.fixed:
            continue
        n_vars += 1
        if v.value is None:
            continue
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
        "worst_constraint": worst,
        "max_bound_violation": max_b,
        "worst_variable": worst_v,
    }


def verify_solution(m, tol: float = DEFAULT_TOL, method: str = "auto", abs_floor: float = DEFAULT_ABS_FLOOR,
                    abs_tol: float = DEFAULT_ABS_TOL) -> dict:
    """Measure residuals and bound violations at the model's current point.

    Returns a dict with the measures above, plus ``tol`` and ``passed``
    (``max_rel_residual <= tol and max_bound_violation <= tol``).
    """
    result = None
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
        result["max_rel_residual"] <= tol and result["max_bound_violation"] <= tol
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
