"""M1 component tests: real WaterTAP flowsheets and Ipopt (run locally, not in CI)."""

import pytest

pytest.importorskip("watertap")

import pyomo.environ as pyo  # noqa: E402

from pse_nlp_benchmarker.problems import build_model, load_problem  # noqa: E402
from pse_nlp_benchmarker.runner import RunSettings, run_benchmark  # noqa: E402
from pse_nlp_benchmarker.state.cache import build_state, restore_model  # noqa: E402
from pse_nlp_benchmarker.state.model_state import ModelState, diff_states  # noqa: E402

pytestmark = [
    pytest.mark.component,
    pytest.mark.skipif(not pyo.SolverFactory("ipopt").available(exception_flag=False), reason="ipopt not available"),
]

PROBLEMS = ["watertap.ro_erd", "watertap.seawater_ro"]
SOLVERS = ["ipopt-watertap", "ipopt_v2", "ipopt_v2_presolve", "ipopt_v2_wtscale"]


@pytest.mark.parametrize("problem", PROBLEMS)
def test_modelstate_gate(problem, tmp_path):
    """Fresh build + initialize vs build + setup + restore: exactly identical."""
    cfg = load_problem(problem)
    fresh = build_state(cfg, tmp_path / "state.json")
    m, _ = restore_model(cfg, tmp_path / "state.json")
    assert diff_states(fresh, ModelState.capture(m)) == {}


@pytest.fixture(scope="module")
def m1_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("m1")
    settings = RunSettings(problems=PROBLEMS, solvers=SOLVERS, tracks=["square"], steps=["base"],
                           time_limit_s=300, timeout_margin_s=300)
    return run_benchmark(settings, root / "out", root / "cache", log=lambda *_: None)


def _cases(results, solver=None):
    return [c for c in results["cases"] if solver is None or c["solver"] == solver]


def test_exit_run_has_every_case(m1_run):
    assert len(m1_run["cases"]) == len(PROBLEMS) * len(SOLVERS)


def test_ground_truth_solves_every_problem(m1_run):
    for c in _cases(m1_run, "ipopt-watertap"):
        assert c["verified_solved"], (c["case_id"], c["status"], c["error"])


def test_effective_options_match_the_table(m1_run):
    for c in _cases(m1_run):
        assert c["options_check"]["checked"] and c["options_check"]["ok"], (c["case_id"], c["options_check"])


def test_results_record_solver_identity(m1_run):
    for c in _cases(m1_run):
        assert c["solver_info"]["linear_solver"] == "ma27"
        assert c["iterations"] is not None and c["log_path"].endswith("solver.log")
