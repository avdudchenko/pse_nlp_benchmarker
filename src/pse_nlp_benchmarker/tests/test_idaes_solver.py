"""ipopt-idaes (IDAES get_solver() as shipped): registry, expected options, report styling."""

import pytest

from pse_nlp_benchmarker.report import svg
from pse_nlp_benchmarker.report.data import family_and_variant, family_label, family_slots
from pse_nlp_benchmarker.solvers import get_adapter, list_solvers
from pse_nlp_benchmarker.solvers.options import check_options
from pse_nlp_benchmarker.versions import relevant_versions


@pytest.mark.unit
def test_registered_with_shipped_defaults():
    assert "ipopt-idaes" in list_solvers()
    assert get_adapter("ipopt-idaes").id == "ipopt-idaes"
    used = {"nlp_scaling_method": "gradient-based", "tol": 1e-6, "max_iter": 200,
            "output_file": "x/solver.log", "print_user_options": "yes", "max_cpu_time": 900}
    assert check_options("ipopt-idaes", used, None, "ma27")["ok"]
    # an aligned option (e.g. the benchmark's 1e-8 tolerances) is a mismatch: it must run as shipped
    bad = check_options("ipopt-idaes", {**used, "constr_viol_tol": 1e-8}, None, "ma27")
    assert not bad["ok"] and "constr_viol_tol" in bad["mismatches"][0]
    assert not check_options("ipopt-idaes", {**used, "max_iter": 3000}, None, "ma27")["ok"]


@pytest.mark.unit
def test_report_family_shares_slot_1_color_with_a_star():
    assert family_and_variant("ipopt-idaes") == ("ipopt-idaes", "main")
    assert family_label("ipopt-idaes").startswith("Ipopt-IDAES")
    slots = family_slots(["ipopt-watertap", "ipopt-idaes", "brand_new_solver"])
    assert slots["ipopt-idaes"] == 9 and slots["brand_new_solver"] == 0  # palette full: unknown -> "other"
    assert svg.SHAPES[9] == "star" and svg.marker(9, 10, 10).startswith('<polygon class="mk s9"')
    assert svg.marker(9, 10, 10).count(",") == 10  # 10 star points


@pytest.mark.unit
def test_prime_external_functions():
    import pyomo.environ as pyo

    from pse_nlp_benchmarker.metrics import prime_external_functions

    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=2.0)
    m.c = pyo.Constraint(expr=m.x**2 == 4)
    assert prime_external_functions(m) == 0  # no external functions: nothing to do
    calls = []
    m.f = pyo.ExternalFunction(lambda a: calls.append(a) or a)
    m.d = pyo.Constraint(expr=m.f(m.x) == 2)
    assert prime_external_functions(m) == 2 and calls == [2.0]  # evaluated in Python once
    assert prime_external_functions(m) == 0 and calls == [2.0]  # only once per model
    assert pyo.value(m.x) == 2.0


@pytest.mark.unit
def test_version_tags():
    deps = relevant_versions("ipopt-idaes", "idaes.methanol")
    assert {"idaes-pse", "exe:ipopt", "idaes-examples"} <= deps and "watertap" not in deps


@pytest.mark.unit
def test_pounce_model_name_without_spaces():
    import pyomo.environ as pyo

    from pse_nlp_benchmarker.solvers.pounce import _space_free_name

    m = pyo.ConcreteModel(name="Steam Cycle Model")
    m.x = pyo.Var()
    with _space_free_name(m):
        assert m.name == "Steam_Cycle_Model" and m.x.name == "x"
    assert m.name == "Steam Cycle Model"  # restored
    plain = pyo.ConcreteModel()
    with _space_free_name(plain):
        assert plain.name == "unknown"
