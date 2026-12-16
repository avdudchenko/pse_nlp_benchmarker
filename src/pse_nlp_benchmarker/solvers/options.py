"""Expected options for every solver config, as data.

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

# Pounce: same defaults, FERAL, and the retries set explicitly (retries on)
_POUNCE_RETRIES = {
    "mu_strategy_fallback": "yes",
    "infeasibility_mu_strategy_retry": "yes",
    "infeasibility_perturbed_start_retry": "yes",
    "dual_divergence_retry": "yes",
}
_POUNCE = {**_COMMON_TOL, "max_iter": 3000, "linear_solver": "feral", **_POUNCE_RETRIES}

# Uno: requested options (unopy has no effective-options report); presets differ only in "preset"
_UNO = {"primal_tolerance": 1e-8, "dual_tolerance": 1e-8, "max_iterations": 3000, "logger": "INFO"}
_UNO_FS = {"use_function_scaling": True, "function_scaling_threshold": 100.0, "function_scaling_lower_bound": 1e-8}
_UNO_INSTRUMENTATION = {"time_limit"}

EXPECTED_SOLVER_OPTIONS: dict[str, dict] = {
    # WaterTAP sets no max_iter / linear_solver: Ipopt defaults (3000, ma27 with HSL)
    "ipopt-watertap": {**_COMMON_TOL, "nlp_scaling_method": "user-scaling"},
    # IDAES get_solver() as shipped: IDAES config defaults only; Ipopt's own defaults otherwise
    "ipopt-idaes": {"nlp_scaling_method": "gradient-based", "tol": 1e-6, "max_iter": 200},
    "ipopt_v2": {**_V2, "nlp_scaling_method": "gradient-based"},
    "ipopt_v2_presolve": {**_V2, "nlp_scaling_method": "gradient-based"},
    "ipopt_v2_wtscale": {**_V2, "nlp_scaling_method": "user-scaling"},
    "pounce_v2": {**_POUNCE, "nlp_scaling_method": "gradient-based"},
    "pounce_v2_presolve": {**_POUNCE, "nlp_scaling_method": "gradient-based"},
    "pounce_v2_wtscale": {**_POUNCE, "nlp_scaling_method": "user-scaling"},
    "uno_ipopt": {"preset": "ipopt", **_UNO, **_UNO_FS},
    "uno_ipopt_presolve": {"preset": "ipopt", **_UNO, **_UNO_FS},
    "uno_ipopt_wtscale": {"preset": "ipopt", **_UNO, "use_function_scaling": False},
    "uno_filtersqp": {"preset": "filtersqp", **_UNO, **_UNO_FS},
    "uno_filtersqp_presolve": {"preset": "filtersqp", **_UNO, **_UNO_FS},
    "uno_filtersqp_wtscale": {"preset": "filtersqp", **_UNO, "use_function_scaling": False},
}

# ipopt_v2 with another shipped linear solver: same options except linear_solver
for _ls in ("ma57", "ma97", "mumps"):
    for _sfx, _scaling in (("", "gradient-based"), ("_presolve", "gradient-based"), ("_wtscale", "user-scaling")):
        EXPECTED_SOLVER_OPTIONS[f"ipopt_v2_{_ls}{_sfx}"] = {**_V2, "linear_solver": _ls, "nlp_scaling_method": _scaling}

EXPECTED_WRITER_CONFIG: dict[str, dict | None] = {
    "ipopt-watertap": None,  # legacy interface: suffixes exported, no v2 writer config
    "ipopt-idaes": None,
    "ipopt_v2": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "ipopt_v2_presolve": {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True},
    "ipopt_v2_wtscale": {"scale_model": False, "linear_presolve": False, "skip_trivial_constraints": True},
    "pounce_v2": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "pounce_v2_presolve": {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True},
    "pounce_v2_wtscale": {"scale_model": False, "linear_presolve": False, "skip_trivial_constraints": True},
    # Uno: the factors are written into the .nl file (scale_model=True) in every mode
    "uno_ipopt": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "uno_ipopt_presolve": {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True},
    "uno_ipopt_wtscale": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "uno_filtersqp": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
    "uno_filtersqp_presolve": {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True},
    "uno_filtersqp_wtscale": {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True},
}

for _ls in ("ma57", "ma97", "mumps"):
    EXPECTED_WRITER_CONFIG[f"ipopt_v2_{_ls}"] = EXPECTED_WRITER_CONFIG["ipopt_v2"]
    EXPECTED_WRITER_CONFIG[f"ipopt_v2_{_ls}_presolve"] = EXPECTED_WRITER_CONFIG["ipopt_v2_presolve"]
    EXPECTED_WRITER_CONFIG[f"ipopt_v2_{_ls}_wtscale"] = EXPECTED_WRITER_CONFIG["ipopt_v2_wtscale"]

# linear solver Ipopt reports in its banner ("running with linear solver ma27")
EXPECTED_LINEAR_SOLVER: dict[str, str] = {
    "ipopt-watertap": "ma27",
    "ipopt-idaes": "ma27",  # Ipopt's default in the idaes-ext build
    "ipopt_v2": "ma27",
    "ipopt_v2_presolve": "ma27",
    "ipopt_v2_wtscale": "ma27",
    "pounce_v2": "feral",
    "pounce_v2_presolve": "feral",
    "pounce_v2_wtscale": "feral",
}
for _ls in ("ma57", "ma97", "mumps"):
    for _sfx in ("", "_presolve", "_wtscale"):
        EXPECTED_LINEAR_SOLVER[f"ipopt_v2_{_ls}{_sfx}"] = _ls


def expected_for(solver_id: str) -> tuple[dict | None, dict | None, str | None]:
    """``(solver options, writer config, linear solver)`` expected for a config. An option
    variant (``base+tag``) expects its base's, with the variant's options on top.
    ``(None, None, None)`` when the config has no table entry."""
    from pse_nlp_benchmarker.sweeps import SweepError, split_id, variant_overrides

    base, tag = split_id(solver_id)
    if tag is None:
        return (EXPECTED_SOLVER_OPTIONS.get(solver_id), EXPECTED_WRITER_CONFIG.get(solver_id),
                EXPECTED_LINEAR_SOLVER.get(solver_id))
    if base not in EXPECTED_SOLVER_OPTIONS:
        return None, None, None
    try:
        overrides = variant_overrides(solver_id) or {}
    except SweepError:
        return None, None, None
    ls = overrides.get("linear_solver", EXPECTED_LINEAR_SOLVER.get(base))
    return {**EXPECTED_SOLVER_OPTIONS[base], **overrides}, EXPECTED_WRITER_CONFIG.get(base), ls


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
    expected, exp_writer, exp_ls = expected_for(solver_id)
    if expected is None:
        return {"ok": True, "checked": False, "mismatches": []}
    if not effective_options:
        return {"ok": False, "checked": False, "mismatches": ["no effective options captured (solver log missing?)"]}

    mismatches = []
    eff = {k: v for k, v in effective_options.items() if k not in INSTRUMENTATION_OPTIONS | _UNO_INSTRUMENTATION}
    for k, v in expected.items():
        if k not in eff:
            mismatches.append(f"option {k}: expected {v!r}, not set")
        elif not _same(eff[k], v):
            mismatches.append(f"option {k}: expected {v!r}, got {eff[k]!r}")
    for k in sorted(set(eff) - set(expected)):
        mismatches.append(f"option {k}: unexpected (value {eff[k]!r})")

    if exp_writer is not None:
        writer_config = writer_config or {}
        for k, v in exp_writer.items():
            if k not in writer_config or not _same(writer_config[k], v):
                mismatches.append(f"writer {k}: expected {v!r}, got {writer_config.get(k)!r}")

    # exp_ls None: not checked (Uno: bundled default)
    if exp_ls is not None and linear_solver is not None and not _same(linear_solver, exp_ls):
        mismatches.append(f"linear solver: expected {exp_ls}, got {linear_solver}")
    elif exp_ls is not None and linear_solver is None:
        mismatches.append("linear solver: not reported in log banner")

    return {"ok": not mismatches, "checked": True, "mismatches": mismatches}
