import json

import pytest

from pse_nlp_benchmarker.problems.config import parse_problem
from pse_nlp_benchmarker.problems.scaffold import scaffold, write_scaffold
from pse_nlp_benchmarker.runner import score_group


def case(solver, verified=True, outputs=None, objective=None, status="optimal"):
    return {
        "solver": solver,
        "verified_solved": verified,
        "status": status,
        "key_outputs": outputs or {},
        "objective": objective,
        "scored": None,
        "exclusion_reason": None,
        "agreement": None,
    }


@pytest.mark.unit
def test_agreement_against_ground_truth():
    gt = case("ipopt-watertap", outputs={"LCOW": 0.5, "area": 100.0}, objective=0.5)
    same = case("ipopt_v2", outputs={"LCOW": 0.5 * (1 + 1e-6), "area": 100.0}, objective=0.5)
    other = case("ipopt_v2_presolve", outputs={"LCOW": 0.52, "area": 100.0}, objective=0.52)
    failed = case("pounce_v2", verified=False, status="infeasible")
    score_group([gt, same, other, failed], rtol=1e-4)
    assert all(c["scored"] for c in (gt, same, other, failed))
    assert same["agreement"]["agrees"] and same["agreement"]["max_rel_diff"] == pytest.approx(1e-6)
    assert not other["agreement"]["agrees"] and other["agreement"]["rel_diff"]["LCOW"] == pytest.approx(0.04)
    assert gt["agreement"] is None and failed["agreement"] is None  # nothing to compare


@pytest.mark.unit
def test_base_case_unscored_when_ground_truth_fails():
    gt = case("ipopt-watertap", verified=False, status="infeasible")
    v2 = case("ipopt_v2")
    score_group([gt, v2], rtol=1e-4, step="base")
    assert gt["scored"] is False and v2["scored"] is False
    assert "did not solve the base case" in v2["exclusion_reason"]


@pytest.mark.unit
def test_hard_step_scored_via_continuation_with_continuation_as_reference():
    gt = case("ipopt-watertap", verified=False, status="max_iter")
    good = case("pounce_v2", outputs={"LCOW": 0.61})
    other = case("uno_ipopt", outputs={"LCOW": 0.70})
    cont = {"status": "feasible", "key_outputs": {"LCOW": 0.61}, "objective": None, "solves": 5,
            "total_iterations": 80, "reached_fraction": 1.0, "substeps": [{"fraction": 1.0, "verified": True}]}
    score_group([gt, good, other], rtol=1e-4, step="large", continuation=cont)
    assert all(c["scored"] for c in (gt, good, other))  # the target is feasible: the failure counts
    assert gt["feasibility"]["evidence"] == "continuation" and not gt["feasibility"]["ground_truth_direct"]
    assert good["agreement"]["agrees"] and good["agreement"]["reference"] == "ipopt-watertap (continuation)"
    assert not other["agreement"]["agrees"]


@pytest.mark.unit
def test_hard_step_scored_when_another_solver_solves_it():
    gt = case("ipopt-watertap", verified=False, status="restoration_failed")
    pounce = case("pounce_v2", outputs={"LCOW": 0.61})
    score_group([gt, pounce], rtol=1e-4, step="medium", continuation={"status": "not_reached"})
    assert gt["scored"] and pounce["scored"]
    assert pounce["feasibility"]["evidence"] == "solved by pounce_v2"
    assert pounce["agreement"] is None  # no reference solution to compare with


@pytest.mark.unit
def test_step_unscored_without_any_feasibility_evidence():
    gt = case("ipopt-watertap", verified=False, status="infeasible")
    v2 = case("ipopt_v2", verified=False, status="infeasible")
    score_group([gt, v2], rtol=1e-4, step="large", continuation={"status": "not_reached"})
    assert gt["scored"] is False and v2["scored"] is False
    assert "no evidence the target is feasible" in v2["exclusion_reason"]


@pytest.mark.unit
def test_scoring_unknown_without_ground_truth():
    v2 = case("ipopt_v2")
    score_group([v2], rtol=1e-4)
    assert v2["scored"] is None and "not in this run" in v2["exclusion_reason"]


@pytest.mark.unit
def test_scaffold_finds_entry_points_and_candidates(tmp_path):
    cfg = scaffold("pse_nlp_benchmarker.problems.toy", "test.toy_scaffold", run=True)
    assert [s["function"] for s in cfg["entry"]["steps"]] == ["set_operating_conditions", "initialize"]
    assert [s["kind"] for s in cfg["entry"]["steps"]] == ["setup", "initialize"]
    names = [c["var"] for c in cfg["notes"]["candidate_decision_variables"]]
    assert names == ["fs.feed"]
    assert cfg["notes"]["degrees_of_freedom_after_steps"] == 0
    out = write_scaffold(cfg, tmp_path / "toy_scaffold.json")
    loaded = json.loads(out.read_text())
    parse_problem({k: v for k, v in loaded.items()})  # a scaffold is a valid config
    with pytest.raises(SystemExit, match="already exists"):
        write_scaffold(cfg, out)


@pytest.mark.unit
def test_per_problem_ground_truth():
    """A problem whose package solves it with ipopt_v2 (PrOMMiS) has that as its ground
    truth: it decides scoring and is the agreement reference; ipopt-watertap is just
    another solver there."""
    v2 = case("ipopt_v2_presolve", outputs={"R": 0.2}, objective=1.0)
    wt = case("ipopt-watertap", verified=False, status="restoration_failed")
    other = case("pounce_v2", outputs={"R": 0.3}, objective=2.0)
    score_group([wt, v2, other], rtol=1e-4, step="base", ground_truth="ipopt_v2_presolve")
    assert all(c["scored"] for c in (wt, v2, other))
    assert other["agreement"]["reference"] == "ipopt_v2_presolve" and not other["agreement"]["agrees"]
    assert v2["agreement"] is None


@pytest.mark.unit
def test_ground_truth_must_be_a_known_solver():
    from pse_nlp_benchmarker.problems.config import ConfigError

    data = {"id": "x.y", "schema_version": 1, "package": "x", "entry": {"module": "math"}}
    assert parse_problem(dict(data)).ground_truth == "ipopt-watertap"
    assert parse_problem({**data, "ground_truth": "ipopt_v2_presolve"}).ground_truth == "ipopt_v2_presolve"
    with pytest.raises(ConfigError, match="ground_truth"):
        parse_problem({**data, "ground_truth": "not_a_solver"})
