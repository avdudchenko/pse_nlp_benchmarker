"""Merging per-problem shards into one run (no solver needed)."""

import json

import pytest

from pse_nlp_benchmarker.merge import merge_shards
from pse_nlp_benchmarker.runner import RunSettings, run_benchmark


@pytest.fixture(scope="module")
def toy_shard(tmp_path_factory):
    root = tmp_path_factory.mktemp("shards")
    settings = RunSettings(problems=["test.toy"], solvers=["_test_noop"], tracks=["square", "optimize"],
                           steps=["base", "small", "medium", "large"], time_limit_s=1, timeout_margin_s=60)
    run_benchmark(settings, root / "shard-test.toy", root / "cache", log=lambda *_: None)
    return root


@pytest.mark.unit
def test_missing_shard_becomes_crash_cases(toy_shard, tmp_path):
    merged = merge_shards([toy_shard / "shard-test.toy"], tmp_path / "merged",
                          expected_problems=["test.toy", "watertap.ro_erd"], run_id="RUN1")
    assert merged["run_id"] == "RUN1"
    assert merged["settings"]["problems"] == ["test.toy", "watertap.ro_erd"]
    ro = [c for c in merged["cases"] if c["problem"] == "watertap.ro_erd"]
    assert len(ro) == 8  # every (track, step) from the ro_erd config x 1 solver
    assert all(c["status"] == "crash" and "produced no results" in c["error"] for c in ro)
    toy = [c for c in merged["cases"] if c["problem"] == "test.toy"]
    assert len(toy) == 8
    assert (tmp_path / "merged" / "results.json").is_file() and (tmp_path / "merged" / "environment.json").is_file()
    # case folders (logs) were copied, so log paths stay valid relative to the merged dir
    for c in toy:
        if c.get("worker_output_path"):
            assert (tmp_path / "merged" / c["worker_output_path"]).is_file()
    env = json.loads((tmp_path / "merged" / "environment.json").read_text())
    assert env["consistent"] is True and len(env["shards"]) == 1


@pytest.mark.unit
def test_shards_must_share_the_solver_list(toy_shard, tmp_path):
    other = tmp_path / "shard-other"
    other.mkdir()
    res = json.loads((toy_shard / "shard-test.toy" / "results.json").read_text())
    res["settings"]["solvers"] = ["something_else"]
    (other / "results.json").write_text(json.dumps(res))
    with pytest.raises(SystemExit, match="different solver list"):
        merge_shards([toy_shard / "shard-test.toy", other], tmp_path / "m2")


@pytest.mark.unit
def test_no_shards(tmp_path):
    with pytest.raises(SystemExit, match="no shard results"):
        merge_shards([tmp_path], tmp_path / "out")


@pytest.mark.unit
def test_plan_cli(capsys):
    from pse_nlp_benchmarker.cli import main

    assert main(["plan", "--problems", "test.toy", "--solvers", "ipopt-watertap,ipopt_v2"]) == 0
    plan = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert plan["problems"] == ["test.toy"] and plan["solvers_csv"] == "ipopt-watertap,ipopt_v2"
