"""Runner failure handling, using the toy problem and fake solvers (no Ipopt needed)."""

import json

import pytest

from pse_nlp_benchmarker.runner import RunSettings, run_benchmark


@pytest.fixture(scope="module")
def toy_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    settings = RunSettings(
        problems=["test.toy"],
        solvers=["_test_noop", "_test_crash", "_test_hang"],
        tracks=["square"],
        steps=["base"],  # the solved state needs the ground truth (WaterTAP), not available in CI
        time_limit_s=1,
        timeout_margin_s=20,  # covers interpreter + idaes import before the hang starts
    )
    results = run_benchmark(settings, root / "out", root / "cache", log=lambda *_: None)
    return root, results


@pytest.mark.unit
def test_every_case_gets_a_result_and_schema_validates(toy_run):
    root, results = toy_run
    assert [c["solver"] for c in results["cases"]] == ["_test_noop", "_test_crash", "_test_hang"]
    on_disk = json.loads((root / "out" / "results.json").read_text())
    assert on_disk["run_id"] == results["run_id"]
    assert on_disk["environment"]["packages"]["pyomo"]


@pytest.mark.unit
def test_claimed_optimal_is_not_verified(toy_run):
    noop = toy_run[1]["cases"][0]
    assert noop["status"] == "optimal"  # what the "solver" claimed
    assert noop["verified_solved"] is False  # the initialized point isn't a solution
    assert noop["verification"]["worst_constraint"] == "fs.c1"


@pytest.mark.unit
def test_crash_is_recorded_and_run_continues(toy_run):
    crash = toy_run[1]["cases"][1]
    assert crash["status"] == "crash" and "exited with code 3" in crash["error"]
    assert crash["worker_output_path"].endswith("worker.out")


@pytest.mark.unit
def test_hang_is_killed_and_recorded_as_time_limit(toy_run):
    hang = toy_run[1]["cases"][2]
    assert hang["status"] == "time_limit" and "killed by runner" in hang["error"]
    assert hang["wall_time_s"] >= 20


@pytest.mark.unit
def test_cases_needing_solved_state(tmp_path):
    """optimize/step cases start from the solved state. Without WaterTAP (CI) the
    ground truth can't build it, and the cases are state_failed, not crashes."""
    settings = RunSettings(problems=["test.toy"], solvers=["_test_noop"], tracks=["optimize"], steps=["base"],
                           time_limit_s=60, timeout_margin_s=60)
    results = run_benchmark(settings, tmp_path / "out", tmp_path / "cache", log=lambda *_: None)
    (c,) = results["cases"]
    try:
        import watertap  # noqa: F401
    except ImportError:
        assert c["status"] == "state_failed" and "solved base state unavailable" in c["error"]
    else:  # with WaterTAP installed the solved state builds, and the noop "solver" claims optimal
        assert c["status"] == "optimal" and c["case_info"]["start"] == "solved"


@pytest.mark.unit
def test_state_cache_is_reused(toy_run, tmp_path):
    root, _ = toy_run
    cached = list((root / "cache" / "test.toy").rglob("initialized-*.json"))
    assert len(cached) == 1
    settings = RunSettings(problems=["test.toy"], solvers=["_test_noop"], tracks=["square"], steps=["base"],
                           time_limit_s=1, timeout_margin_s=60)
    results = run_benchmark(settings, tmp_path / "out2", root / "cache", log=lambda *_: None)
    assert results["cases"][0]["status"] == "optimal"
    assert not (tmp_path / "out2" / "state").exists()  # no rebuild happened
