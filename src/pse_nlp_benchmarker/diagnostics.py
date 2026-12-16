"""Starting-point diagnostics: did the solver's bound push move the start?

Square and optimize cases start from a cached state, close to a solution. Interior-point
solvers first move every variable that sits on or near a bound into the interior
(Ipopt's ``bound_push`` / ``bound_frac``, default 1e-2; the v2 configs also set
``bound_relax_factor=0``, so a variable exactly on its bound is always moved). The
worker records, per case:

* the start's own verification (residuals and bound violations at the restored point,
  before the solve) and ``n_near_bounds``, the free variables the default push would
  move (``metrics.near_bounds``);
* ``initial_inf_pr`` / ``initial_inf_du``: the solver's iteration-0 row, i.e. the point
  it actually starts from, after the push (``solvers.ipopt_log``).

``push_moved`` compares them: the solver's iteration-0 primal infeasibility is more than
``PUSH_RATIO`` times the start's own largest absolute residual (and above
``PUSH_INF_PR``). Without the push the two agree to within the solver's scaling, which
on these models is far less than a factor of 100. A first real run (watertap.oaro,
2026-12-15) showed why the comparison is with the start's residual rather than a
feasibility test: the starts are rarely converged to 1e-6. Square/base starts from the
initialized state, and step cases are perturbed on purpose.

+-------------------+----------------+-------------------+----------------------+
| oaro case         | start residual | iteration 0, base | iteration 0, bp 1e-8 |
+===================+================+===================+======================+
| square / small    | 0.045          | 875 (moved)       | 1.9                  |
| square / medium   | 0.10           | 1030 (moved)      | 4.5                  |
| square / base     | 1000           | 1000              | 1000                 |
+-------------------+----------------+-------------------+----------------------+

``push_moved`` is ``None`` when it can't be decided: no iteration log (Uno), or the
start couldn't be evaluated.
"""

from __future__ import annotations

PUSH_INF_PR = 1e-4
"""Iteration-0 primal infeasibility below which a start never counts as moved."""

PUSH_RATIO = 100.0
"""How far above the start's own residual the iteration-0 infeasibility must be."""

_START_KEYS = ("passed", "max_residual", "max_abs_residual", "max_bound_violation", "n_near_bounds", "method")


def start_point_record(start_verification: dict | None, log=None, error: str | None = None) -> dict:
    """The ``start_point`` field of a case: the start's verification summary plus the
    solver's iteration-0 values (``log`` is an ``IpoptLog``, or None for solvers without one)."""
    ver = start_verification or {}
    rec = {f"start_{k}" if k in ("passed",) else k: ver.get(k) for k in _START_KEYS}
    rec["start_feasible"] = rec.pop("start_passed")
    rec["initial_inf_pr"] = getattr(log, "initial_inf_pr", None)
    rec["initial_inf_du"] = getattr(log, "initial_inf_du", None)
    rec["push_moved"] = push_moved(rec)
    if error:
        rec["error"] = error
    return rec


def push_moved(rec: dict, threshold: float = PUSH_INF_PR, ratio: float = PUSH_RATIO) -> bool | None:
    """Whether the bound push moved the start (see the module docstring)."""
    inf_pr, start = rec.get("initial_inf_pr"), rec.get("max_abs_residual")
    if inf_pr is None or start is None:
        return None
    near = rec.get("n_near_bounds")
    if near is not None and near == 0:
        return False
    return inf_pr > max(threshold, ratio * start)
