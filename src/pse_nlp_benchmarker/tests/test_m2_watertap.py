"""M2 component tests: optimize + step tracks on WaterTAP and on the toy problem
with real Ipopt (run locally, not in CI)."""

import pytest

pytest.importorskip("watertap")

import pyomo.environ as pyo  # noqa: E402

from pse_nlp_benchmarker.runner import RunSettings, run_benchmark  # noqa: E402

pytestmark = [
    pytest.mark.component,
    pytest.mark.skipif(not pyo.SolverFactory("ipopt").available(exception_flag=False), reason="ipopt not available"),
]

SOLVERS = ["ipopt-watertap", "ipopt_v2", "ipopt_v2_presolve", "ipopt_v2_wtscale"]


@pytest.fixture(scope="module")
def m2_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("m2")
    settings = RunSettings(problems=["test.toy", "watertap.ro_erd", "watertap.gac"], solvers=SOLVERS,
                           tracks=["square", "optimize"],  # cold: see test_m11_os_cold
                           time_limit_s=300, timeout_margin_s=300)
    return run_benchmark(settings, root / "out", root / "cache", log=lambda *_: None)


def _by(results, problem, track, step, solver):
    return next(c for c in results["cases"] if (c["problem"], c["track"], c["step"], c["solver"]) == (problem, track, step, solver))


def test_every_track_and_step_runs(m2_run):
    assert len(m2_run["cases"]) == 3 * 8 * len(SOLVERS)


@pytest.mark.parametrize("problem", ["test.toy", "watertap.ro_erd", "watertap.gac"])
def test_ground_truth_solves_every_case(m2_run, problem):
    for c in m2_run["cases"]:
        if c["problem"] == problem and c["solver"] == "ipopt-watertap":
            assert c["verified_solved"] and c["scored"], (c["case_id"], c["status"], c["error"])


def test_cases_start_from_the_right_state(m2_run):
    assert _by(m2_run, "watertap.gac", "square", "base", "ipopt_v2")["case_info"]["start"] == "initialized"
    for track, step in [("square", "large"), ("optimize", "base"), ("optimize", "large")]:
        assert _by(m2_run, "watertap.gac", track, step, "ipopt_v2")["case_info"]["start"] == "solved"


def test_toy_optimum_is_analytic(m2_run):
    # maximize feed s.t. x <= x_max, x - y = 0.5, x^2 + y^2 = feed (feed <= 9)
    for step, x_max in [("base", 1.8), ("small", 2.0), ("medium", 2.2)]:
        c = _by(m2_run, "test.toy", "optimize", step, "ipopt-watertap")
        assert c["key_outputs"]["feed"] == pytest.approx(x_max**2 + (x_max - 0.5) ** 2, rel=1e-6)
    large = _by(m2_run, "test.toy", "optimize", "large", "ipopt-watertap")
    assert large["key_outputs"]["feed"] == pytest.approx(9.0, rel=1e-6)  # bound active


def test_steps_reach_their_targets(m2_run):
    for step, target in [("small", 0.54), ("medium", 0.58), ("large", 0.62)]:
        c = _by(m2_run, "watertap.ro_erd", "optimize", step, "ipopt-watertap")
        assert c["key_outputs"]["water_recovery"] == pytest.approx(target)
    for step, target in [("small", 0.15), ("medium", 0.08), ("large", 0.02)]:
        c = _by(m2_run, "watertap.gac", "optimize", step, "ipopt-watertap")
        assert c["key_outputs"]["conc_ratio_avg"] == pytest.approx(target, rel=1e-6)


def test_tighter_effluent_target_costs_more(m2_run):
    lcow = [_by(m2_run, "watertap.gac", "optimize", s, "ipopt-watertap")["key_outputs"]["LCOW"]
            for s in ("base", "small", "medium", "large")]
    assert lcow == sorted(lcow)


def test_verified_solvers_agree_with_ground_truth(m2_run):
    for c in m2_run["cases"]:
        if c["solver"] != "ipopt-watertap" and c["verified_solved"] and c["scored"]:
            assert c["agreement"]["agrees"], (c["case_id"], c["agreement"])


def test_no_option_mismatches(m2_run):
    for c in m2_run["cases"]:
        assert c["options_check"]["ok"], (c["case_id"], c["options_check"])
