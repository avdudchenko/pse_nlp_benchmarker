import math

import pytest

from pse_nlp_benchmarker.metrics import objective_value, verify_solution
from pse_nlp_benchmarker.problems import build_model, load_problem


def _solved_toy():
    m, _ = build_model(load_problem("test.toy"))
    # exact solution of x^2 + y^2 = 4, x - y = 0.5:  2y^2 + y - 3.75 = 0
    y = (-1 + math.sqrt(1 + 8 * 3.75)) / 4
    m.fs.y.set_value(y)
    m.fs.x.set_value(y + 0.5)
    m.fs.product.set_value(2 * (y + 0.5) + 1)
    return m


@pytest.mark.unit
def test_pyomo_verification_passes_at_solution():
    v = verify_solution(_solved_toy(), method="pyomo")
    assert v["passed"] and v["max_rel_residual"] < 1e-12 and v["max_bound_violation"] == 0
    assert v["n_cons"] == 3 and v["n_vars"] == 3


@pytest.mark.unit
def test_pyomo_verification_fails_off_solution_and_names_worst_constraint():
    m, _ = build_model(load_problem("test.toy"))  # initialized, not solved
    v = verify_solution(m, method="pyomo")
    assert not v["passed"]
    assert v["worst_constraint"] == "fs.c1"


@pytest.mark.unit
def test_bound_violation_detected():
    m = _solved_toy()
    m.fs.x.setub(1.0)
    v = verify_solution(m, method="pyomo")
    assert not v["passed"] and v["worst_variable"] == "fs.x"


@pytest.mark.unit
def test_objective_value_none_for_square_problem():
    assert objective_value(_solved_toy()) is None


@pytest.mark.component
def test_pynumero_and_pyomo_agree():
    pytest.importorskip("pyomo.contrib.pynumero.asl")
    from pyomo.contrib.pynumero.asl import AmplInterface

    if not AmplInterface.available():
        pytest.skip("PyNumero ASL library not available")
    m, _ = build_model(load_problem("test.toy"))
    a = verify_solution(m, method="pynumero")
    b = verify_solution(m, method="pyomo")
    assert a["method"] == "pynumero" and a["worst_constraint"] == b["worst_constraint"]
    assert a["max_abs_residual"] == pytest.approx(b["max_abs_residual"])
