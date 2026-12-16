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


def _small_model(residual, scale, var_sf=None):
    """y = x with terms of size ~scale, perturbed by an absolute residual; ``var_sf``
    sets an IDAES scaling factor on both variables."""
    import pyomo.environ as pyo

    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=scale)
    m.y = pyo.Var(initialize=scale + residual)
    m.c = pyo.Constraint(expr=m.y == m.x)
    if var_sf is not None:
        from idaes.core.util.scaling import set_scaling_factor

        set_scaling_factor(m.x, var_sf)
        set_scaling_factor(m.y, var_sf)
    return m


@pytest.mark.component
@pytest.mark.parametrize(
    "residual,scale,var_sf,passed",
    [
        (3.5e-13, 0.0, None, True),     # trace quantity (e.g. tss in RO permeate): noise, not a violation
        (3.5e-13, 1e-12, None, True),
        (5e-9, 0.0, 1.0, True),         # MVC trace water flow (scaling factor 1): passes the scaled test
        (6.4e-9, 2.5e-8, 1e5, False),   # GAC eq_number_bi on Uno's false point (variables scaled 1e5+)
        (6.4e-9, 2.5e-8, 1e8, False),
        (1e-3, 1e5, None, True),        # 1e-3 on a 1e5 balance: small relative to the terms
        (1e-3, 1e5, 1e-5, True),        # ... and in scaled variables
        (1.0, 1e5, None, False),
        (1e-5, 0.0, None, False),       # no scaling: the scaled test is absolute at tol
    ],
)
def test_verification_abs_tol_relative_and_scaled(residual, scale, var_sf, passed):
    from pyomo.contrib.pynumero.asl import AmplInterface

    if not AmplInterface.available():
        pytest.skip("PyNumero ASL library not available")
    v = verify_solution(_small_model(residual, scale, var_sf), method="pynumero")
    assert v["passed"] is passed, v
    assert v["max_residual"] == pytest.approx(min(v["max_rel_residual"], v["max_scaled_residual"]))


@pytest.mark.unit
def test_pyomo_fallback_applies_abs_tol():
    assert verify_solution(_small_model(3.5e-13, 0.0), method="pyomo")["passed"]
    # the fallback has no Jacobian, so its scale floor is 1: 1e-5 absolute fails tol=1e-6
    assert not verify_solution(_small_model(1e-5, 0.0), method="pyomo")["passed"]


@pytest.mark.unit
@pytest.mark.parametrize("method", ["pyomo", "auto"])
def test_constraint_undefined_at_point_fails_cleanly(method):
    # honor_original_bounds can return x exactly on a bound where a body divides by it
    import pyomo.environ as pyo

    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 10), initialize=0.0)
    m.y = pyo.Var(initialize=1.0)
    m.c = pyo.Constraint(expr=m.y == 1 / m.x)
    v = verify_solution(m, method=method)
    assert not v["passed"]
    assert v["worst_constraint"] == "c"
