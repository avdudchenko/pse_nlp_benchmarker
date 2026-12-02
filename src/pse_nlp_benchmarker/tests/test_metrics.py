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


def _small_model(residual, scale):
    """y = x with terms of size ~scale, perturbed by an absolute residual."""
    import pyomo.environ as pyo

    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=scale)
    m.y = pyo.Var(initialize=scale + residual)
    m.c = pyo.Constraint(expr=m.y == m.x)
    return m


@pytest.mark.component
@pytest.mark.parametrize(
    "residual,scale,passed",
    [
        (3.5e-13, 0.0, True),     # trace quantity (e.g. tss in RO permeate): noise, not a violation
        (3.5e-13, 1e-12, True),
        (6.4e-9, 2.5e-8, False),  # GAC eq_number_bi on Uno's false point: a real violation
        (1e-3, 1e5, True),        # 1e-3 on a 1e5 balance: small relative to the terms
        (1.0, 1e5, False),
    ],
)
def test_verification_abs_tol_and_relative_scale(residual, scale, passed):
    from pyomo.contrib.pynumero.asl import AmplInterface

    if not AmplInterface.available():
        pytest.skip("PyNumero ASL library not available")
    v = verify_solution(_small_model(residual, scale), method="pynumero")
    assert v["passed"] is passed, v


@pytest.mark.unit
def test_pyomo_fallback_applies_abs_tol():
    assert verify_solution(_small_model(3.5e-13, 0.0), method="pyomo")["passed"]
    # the fallback has no Jacobian, so its scale floor is 1: 1e-5 absolute fails tol=1e-6
    assert not verify_solution(_small_model(1e-5, 0.0), method="pyomo")["passed"]
