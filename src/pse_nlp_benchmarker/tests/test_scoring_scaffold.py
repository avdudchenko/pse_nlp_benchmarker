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
def test_cases_unscored_when_ground_truth_fails():
    gt = case("ipopt-watertap", verified=False, status="infeasible")
    v2 = case("ipopt_v2")
    score_group([gt, v2], rtol=1e-4)
    assert gt["scored"] is False and v2["scored"] is False
    assert "did not reach a verified solution" in v2["exclusion_reason"]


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
