"""M3 component tests: Pounce and Uno on the toy problem and GAC (need Ipopt, WaterTAP,
and pyomo-pounce / unopy; each solver family skips if its package is missing)."""

import importlib.util

import pytest

pytest.importorskip("watertap")

import pyomo.environ as pyo  # noqa: E402

from pse_nlp_benchmarker.runner import RunSettings, run_benchmark  # noqa: E402

HAVE_POUNCE = importlib.util.find_spec("pyomo_pounce") is not None
HAVE_UNO = importlib.util.find_spec("unopy") is not None

POUNCE = ["pounce_v2", "pounce_v2_presolve", "pounce_v2_wtscale"] if HAVE_POUNCE else []
UNO = (["uno_ipopt", "uno_ipopt_presolve", "uno_ipopt_wtscale",
        "uno_filtersqp", "uno_filtersqp_presolve", "uno_filtersqp_wtscale"] if HAVE_UNO else [])

pytestmark = [
    pytest.mark.component,
    pytest.mark.skipif(not pyo.SolverFactory("ipopt").available(exception_flag=False), reason="ipopt not available"),
    pytest.mark.skipif(not (POUNCE or UNO), reason="neither pyomo-pounce nor unopy installed"),
]

PROBLEMS = ["test.toy", "watertap.gac"]


@pytest.fixture(scope="module")
def m3_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("m3")
    settings = RunSettings(problems=PROBLEMS, solvers=["ipopt-watertap", *POUNCE, *UNO],
                           tracks=["square", "optimize"], steps=["base", "large"], time_limit_s=300, timeout_margin_s=300)
    return run_benchmark(settings, root / "out", root / "cache", log=lambda *_: None)


def _cases(results, prefix):
    return [c for c in results["cases"] if c["solver"].startswith(prefix)]


def test_ground_truth_solves_every_case(m3_run):
    for c in _cases(m3_run, "ipopt-watertap"):
        assert c["verified_solved"] and c["scored"], (c["case_id"], c["status"])


@pytest.mark.skipif(not HAVE_POUNCE, reason="pyomo-pounce not installed")
def test_pounce_solves_and_matches_ground_truth(m3_run):
    for c in _cases(m3_run, "pounce_v2"):
        assert c["verified_solved"], (c["case_id"], c["status"], c["error"])
        assert c["options_check"]["ok"], (c["case_id"], c["options_check"])
        assert c["agreement"]["agrees"], (c["case_id"], c["agreement"])
        assert c["solver_info"]["name"] == "pounce" and c["solver_info"]["linear_solver"].lower() == "feral"
        assert c["solver_info"]["report_path"], c["case_id"]  # JSON report captured
        assert c["retries"]["source"] == "report"


@pytest.mark.skipif(not HAVE_POUNCE, reason="pyomo-pounce not installed")
def test_pounce_retry_is_recorded(tmp_path):
    """A 5-iteration limit makes mu_strategy_fallback re-solve once; both attempts
    are counted and the retry record comes from the JSON report."""
    from pse_nlp_benchmarker.problems import build_model, load_problem
    from pse_nlp_benchmarker.problems.apply import apply_section, ensure_benchmark_block
    from pse_nlp_benchmarker.solvers.ipopt_log import read_ipopt_log
    from pse_nlp_benchmarker.solvers.pounce import PounceV2
    from pse_nlp_benchmarker.worker import _retries

    cfg = load_problem("watertap.gac")
    m, _ = build_model(cfg)
    ensure_benchmark_block(m, cfg)
    apply_section(m, cfg, cfg.optimize, "optimize")
    adapter = PounceV2("pounce_test", presolve=False, scaling="gradient-based", description="", options={"max_iter": 5})
    out = adapter.solve(m, str(tmp_path / "solver.log"), 60)
    log = read_ipopt_log(tmp_path / "solver.log")
    r = _retries(log, out.report)
    assert log.status == "max_iter" and log.iterations_per_attempt == [5, 5] and log.iterations == 10
    assert r["count"] == 1 and r["strategies"] == ["mu_strategy_fallback"] and r["promoted"] is False


@pytest.mark.skipif(not HAVE_UNO, reason="unopy not installed")
def test_uno_options_and_identity(m3_run):
    for c in _cases(m3_run, "uno_"):
        assert c["status"] not in ("crash", "build_failed", "state_failed", "config_failed", "solver_unavailable"), (c["case_id"], c["error"])
        assert c["options_check"]["ok"], (c["case_id"], c["options_check"])
        assert c["solver_info"]["name"] == "uno" and c["solver_info"]["subproblem_solvers"], c["case_id"]
        if c["solver"].startswith("uno_ipopt"):  # barrier preset: MUMPS as linear solver
            assert c["solver_info"]["linear_solver"] == "MUMPS", c["case_id"]


@pytest.mark.skipif(not HAVE_UNO, reason="unopy not installed")
def test_uno_solves_the_toy_problem(m3_run):
    """Adapter sanity: every Uno config solves every toy case (analytic answers).
    Uno's results on the flowsheets are benchmark data, not test expectations; e.g.
    uno_ipopt stops with ALGORITHMIC_ERROR on GAC square/base (feasible point,
    complementarity stalled at ~3e-3) while its presolve/wtscale variants solve it."""
    for c in _cases(m3_run, "uno_"):
        if c["problem"] == "test.toy":
            assert c["verified_solved"], (c["case_id"], c["status"], c["termination_message"])


@pytest.mark.skipif(not HAVE_UNO, reason="unopy not installed")
def test_verified_uno_cases_agree_with_ground_truth(m3_run):
    verified = [c for c in _cases(m3_run, "uno_") if c["verified_solved"]]
    assert verified
    for c in verified:
        assert c["agreement"]["agrees"], (c["case_id"], c["agreement"])


@pytest.mark.skipif(not HAVE_UNO, reason="unopy not installed")
def test_uno_toy_optimum(m3_run):
    for c in _cases(m3_run, "uno_"):
        if c["problem"] == "test.toy" and c["track"] == "optimize" and c["step"] == "base" and c["verified_solved"]:
            assert c["key_outputs"]["feed"] == pytest.approx(1.8**2 + 1.3**2, rel=1e-6)
