"""Expected options for every solver config: section 4 of PLAN.md, as data.

The worker reads the options Ipopt actually used from its log
(``print_user_options``) and compares them with this table. Any difference, missing
option, or unexpected extra option shows up as a mismatch, so a changed upstream
default (a new WaterTAP release, for example) can't change results silently.
"""

from __future__ import annotations

import math

from .base import INSTRUMENTATION_OPTIONS

_COMMON_TOL = {
    "tol": 1e-8,
    "constr_viol_tol": 1e-8,
    "acceptable_constr_viol_tol": 1e-8,
    "bound_relax_factor": 0.0,
    "honor_original_bounds": "no",
}

_V2 = {**_COMMON_TOL, "max_iter": 3000, "linear_solver": "ma27"}

EXPECTED_SOLVER_OPTIONS: dict[str, dict] = {
    # WaterTAP sets no max_iter / linear_solver: Ipopt defaults (3000, ma27 with HSL)
    "ipopt-watertap": {**_COMMON_TOL, "nlp_scaling_method": "user-scaling"},
    "ipopt_v2": {**_V2, "nlp_scaling_method": "gradient-based"},
    "ipopt_v2_presolve": {**_V2, "nlp_scaling_method": "gradient-based"},
    "ipopt_v2_wtscale": {**_V2, "nlp_scaling_method": "user-scaling"},
}

EXPECTED_WRITER_CONFIG: dict[str, dict | None] = {
    "ipopt-watertap": None,  # legacy interface: suffixes exported, no v2 writer config
    "ipopt_v2": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "ipopt_v2_presolve": {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True},
    "ipopt_v2_wtscale": {"scale_model": False, "linear_presolve": False, "skip_trivial_constraints": True},
}

# linear solver Ipopt reports in its banner ("running with linear solver ma27")
EXPECTED_LINEAR_SOLVER: dict[str, str] = {
    "ipopt-watertap": "ma27",
    "ipopt_v2": "ma27",
    "ipopt_v2_presolve": "ma27",
    "ipopt_v2_wtscale": "ma27",
}


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)
    return str(a).strip().lower() == str(b).strip().lower()


def check_options(
    solver_id: str,
    effective_options: dict | None,
    writer_config: dict | None = None,
    linear_solver: str | None = None,
) -> dict:
    """Compare a run's effective options with the expected table.

    Returns ``{"ok": bool, "mismatches": [...], "checked": bool}``. ``checked`` is
    False when the solver id has no table entry (test solvers) or no options were
    captured.
    """
    if solver_id not in EXPECTED_SOLVER_OPTIONS:
        return {"ok": True, "checked": False, "mismatches": []}
    if not effective_options:
        return {"ok": False, "checked": False, "mismatches": ["no effective options captured (solver log missing?)"]}

    mismatches = []
    expected = EXPECTED_SOLVER_OPTIONS[solver_id]
    eff = {k: v for k, v in effective_options.items() if k not in INSTRUMENTATION_OPTIONS}
    for k, v in expected.items():
        if k not in eff:
            mismatches.append(f"option {k}: expected {v!r}, not set")
        elif not _same(eff[k], v):
            mismatches.append(f"option {k}: expected {v!r}, got {eff[k]!r}")
    for k in sorted(set(eff) - set(expected)):
        mismatches.append(f"option {k}: unexpected (value {eff[k]!r})")

    exp_writer = EXPECTED_WRITER_CONFIG.get(solver_id)
    if exp_writer is not None:
        writer_config = writer_config or {}
        for k, v in exp_writer.items():
            if k not in writer_config or not _same(writer_config[k], v):
                mismatches.append(f"writer {k}: expected {v!r}, got {writer_config.get(k)!r}")

    exp_ls = EXPECTED_LINEAR_SOLVER.get(solver_id)
    if exp_ls is not None and linear_solver is not None and not _same(linear_solver, exp_ls):
        mismatches.append(f"linear solver: expected {exp_ls}, got {linear_solver}")
    elif exp_ls is not None and linear_solver is None:
        mismatches.append("linear solver: not reported in log banner")

    return {"ok": not mismatches, "checked": True, "mismatches": mismatches}
