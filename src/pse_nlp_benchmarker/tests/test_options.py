import pytest

from pse_nlp_benchmarker.solvers import list_solvers
from pse_nlp_benchmarker.solvers.options import (
    EXPECTED_LINEAR_SOLVER,
    EXPECTED_SOLVER_OPTIONS,
    EXPECTED_WRITER_CONFIG,
    check_options,
)

V2_OK = {
    "tol": 1e-08,
    "constr_viol_tol": 1e-08,
    "acceptable_constr_viol_tol": 1e-08,
    "bound_relax_factor": 0,
    "honor_original_bounds": "no",
    "max_iter": 3000,
    "linear_solver": "ma27",
    "nlp_scaling_method": "gradient-based",
    # instrumentation, ignored by the check
    "output_file": "x.log",
    "print_user_options": "yes",
    "max_cpu_time": 900,
}
WRITER_OK = {"scale_model": True, "linear_presolve": False, "skip_trivial_constraints": True}


@pytest.mark.unit
def test_every_registered_solver_has_an_options_table():
    for sid in list_solvers():
        assert sid in EXPECTED_SOLVER_OPTIONS
        assert sid in EXPECTED_WRITER_CONFIG
        assert sid in EXPECTED_LINEAR_SOLVER or sid.startswith("uno_")  # Uno: bundled default, not checked


@pytest.mark.unit
def test_matching_options_pass():
    r = check_options("ipopt_v2", V2_OK, WRITER_OK, "ma27")
    assert r == {"ok": True, "checked": True, "mismatches": []}


@pytest.mark.unit
def test_changed_missing_and_extra_options_fail():
    eff = dict(V2_OK, tol=1e-6, mu_strategy="adaptive")
    del eff["max_iter"]
    r = check_options("ipopt_v2", eff, WRITER_OK, "ma27")
    assert not r["ok"]
    text = "\n".join(r["mismatches"])
    assert "option tol" in text and "max_iter" in text and "mu_strategy: unexpected" in text


@pytest.mark.unit
def test_writer_and_linear_solver_are_checked():
    r = check_options("ipopt_v2_presolve", V2_OK, WRITER_OK, "mumps")
    text = "\n".join(r["mismatches"])
    assert "writer linear_presolve" in text and "linear solver" in text


@pytest.mark.unit
def test_watertap_has_no_writer_config_and_uses_user_scaling():
    eff = {k: v for k, v in V2_OK.items() if k not in ("max_iter", "linear_solver")}
    eff["nlp_scaling_method"] = "user-scaling"
    assert check_options("ipopt-watertap", eff, None, "ma27")["ok"]


@pytest.mark.unit
def test_unknown_solver_is_not_checked():
    assert check_options("_test_noop", {"anything": 1}) == {"ok": True, "checked": False, "mismatches": []}
