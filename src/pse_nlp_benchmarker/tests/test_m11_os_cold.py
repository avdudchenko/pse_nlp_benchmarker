"""M11: the cold-start track and per-OS runs (no solver)."""

import copy
import json

import pytest

from pse_nlp_benchmarker.environment import os_name, run_os
from pse_nlp_benchmarker.problems import load_problem
from pse_nlp_benchmarker.problems.config import parse_problem
from pse_nlp_benchmarker.report.build import SiteBuilder, build_site
from pse_nlp_benchmarker.report.data import COLD, INIT_TRACKS, Report, os_differences
from pse_nlp_benchmarker.runner import score_group
from pse_nlp_benchmarker.tests.test_report import case, results  # noqa: F401  (fixture)
from pse_nlp_benchmarker.versions import load_history, trends

GT = "ipopt-watertap"


def _cfg(**extra):
    data = {"id": "test.t", "schema_version": 1, "package": "test",
            "entry": {"module": "pse_nlp_benchmarker.problems.toy", "build": "build"}, "square": {}}
    data.update(extra)
    return parse_problem(data)


# ------------------------------------------------------------------ config
@pytest.mark.unit
def test_cold_track_follows_square():
    cfg = _cfg()
    assert cfg.tracks() == ["square", "cold"]
    assert cfg.steps_for(COLD) == ["base"]
    assert not cfg.needs_solved_state(COLD, "base") and cfg.needs_initialized_state(COLD)
    assert ("cold", "base") in cfg.cases()
    assert _cfg(cold_start=False).tracks() == ["square"]
    # an explicit track list keeps cold while it has square; optimize-only problems have none
    assert _cfg(tracks=["square"]).tracks() == ["square", "cold"]
    assert "cold" not in load_problem("watertap.oaro_multi").tracks()
    assert "cold" in load_problem("watertap.ro_erd").tracks()


# ------------------------------------------------------------------ scoring
def _group(solver_states, iters=10):
    return [case("p.x", "cold", "base", s, verified=v, iterations=iters, key_outputs={"y": 1.0 if v else None})
            for s, v in solver_states]


@pytest.mark.unit
def test_cold_scored_against_initialized_ground_truth():
    ref = case("p.x", "square", "base", GT, key_outputs={"y": 1.0})
    g = _group([(GT, False), ("ipopt_v2", True)])
    g[1]["key_outputs"] = {"y": 2.0}  # a different local solution
    score_group(g, 1e-4, step="base", ground_truth=GT, reference=ref)
    assert all(c["scored"] for c in g)  # ground truth failing cold doesn't unscore the group
    assert g[0]["feasibility"]["evidence"] == "ground truth (initialized start)"
    assert g[0]["feasibility"]["ground_truth_direct"] is False
    assert g[1]["agreement"]["reference"] == f"{GT} (initialized start)" and g[1]["agreement"]["agrees"] is False

    # the ground truth's own cold solution is compared too
    g = _group([(GT, True)])
    score_group(g, 1e-4, step="base", ground_truth=GT, reference=ref)
    assert g[0]["agreement"]["agrees"] is True

    # square/base unsolved: no reference, and nothing solved cold -> unscored
    bad = case("p.x", "square", "base", GT, verified=False)
    g = _group([(GT, False), ("ipopt_v2", False)])
    score_group(g, 1e-4, step="cold", ground_truth=GT, reference=bad)
    assert all(c["scored"] is False for c in g)


# ------------------------------------------------------------------ report: cold kept apart
@pytest.mark.unit
def test_cold_is_kept_out_of_the_aggregates(results, tmp_path):  # noqa: F811
    results["cases"] += [case("watertap.x", "cold", "base", GT, verified=False, status="max_iter"),
                         case("watertap.x", "cold", "base", "ipopt_v2", iterations=55)]
    full = Report(results)
    init, cold = full.subset(INIT_TRACKS), full.subset((COLD,))
    assert len(full.cases) == len(init.cases) + 2 and len(cold.cases) == 2
    before = {x["solver"]: x["n"] for x in Report({**results, "cases": results["cases"][:-2]}).solved_summary()}
    assert {x["solver"]: x["n"] for x in init.solved_summary()} == before
    site = tmp_path / "site"
    SiteBuilder(full, site, None).build()
    page = (site / "cold.html").read_text(encoding="utf-8")
    assert "Cold start against the initialized start" in page and "Cold-start cases" in page
    assert "solved-bars" not in page  # rates and profiles are on the overview
    assert 'data-track="cold"' in (site / "matrix.html").read_text(encoding="utf-8")
    index = (site / "index.html").read_text(encoding="utf-8")
    assert '<select data-scope-select="start">' in index  # Start: initialized / cold, on the overview
    assert 'data-start="cold"' in index and 'id="solved-bars-cold-all"' in index
    assert 'id="solved-bars-initialized-all"' in index


# ------------------------------------------------------------------ OS
@pytest.mark.unit
def test_os_detection():
    assert os_name("Darwin") == "macos" and os_name("Windows") == "windows" and os_name("Linux") == "linux"
    assert run_os({"environment": {"os": "macos"}}) == "macos"
    assert run_os({"environment": {"platform": "Linux-6.8.0-x86_64-with-glibc2.39"}}) == "linux"  # pre-M11
    assert run_os({"environment": {"platform": "Windows-11-10.0.26200-SP0"}}) == "windows"


def _on(res, os_id):
    out = copy.deepcopy(res)
    out["environment"]["os"] = os_id
    return out


@pytest.mark.unit
def test_os_differences_case_by_case(results):  # noqa: F811
    lin, win = _on(results, "linux"), _on(results, "windows")
    for c in win["cases"]:
        if c["case_id"] == "watertap.x/square/base/ipopt_v2":
            c.update(verified_solved=False, status="max_iter", iterations=3000)
        if c["case_id"] == "watertap.x/optimize/base/ipopt-watertap":
            c["iterations"] = 200  # 10x more iterations, still solved
        if c["solver"] == "pounce_v2":
            c["status"] = "solver_unavailable"
    d = os_differences({"windows": Report(win), "linux": Report(lin)})
    assert d["oses"] == ["linux", "windows"]  # Linux first
    kinds = {(r["key"][0], r["key"][1], r["key"][3]): r["kind"] for r in d["rows"]}
    assert kinds == {("watertap.x", "square", "ipopt_v2"): "solved", ("watertap.x", "optimize", GT): "iterations"}
    assert d["per_solver"]["ipopt_v2"]["only_failed"]["windows"] == 1
    assert d["unavailable"] == {"pounce_v2": ["windows"]}
    assert "pounce_v2" not in d["per_solver"]  # unavailable on one OS: run on one OS only


@pytest.mark.unit
def test_site_per_os(results, tmp_path):  # noqa: F811
    dirs = []
    for os_id in ("windows", "linux"):
        d = tmp_path / os_id
        d.mkdir()
        (d / "results.json").write_text(json.dumps(_on(results, os_id)))
        dirs.append(d)
    index = build_site(dirs, tmp_path / "site")
    assert "url=linux/index.html" in index.read_text(encoding="utf-8")  # Linux is the default
    for os_id in ("linux", "windows"):
        page = (tmp_path / "site" / os_id / "index.html").read_text(encoding="utf-8")
        assert "data-os-select" in page and 'value="../windows/index.html"' in page and 'value="../linux/index.html"' in page
        assert f'value="../{os_id}/index.html" selected' in page
        assert (tmp_path / "site" / os_id / "os.html").exists()
    prob = (tmp_path / "site" / "linux" / "problems" / "watertap.x.html").read_text(encoding="utf-8")
    assert 'value="../../windows/problems/watertap.x.html"' in prob
    with pytest.raises(SystemExit, match="same OS"):
        build_site([dirs[0], dirs[0]], tmp_path / "site2")


@pytest.mark.unit
def test_history_per_os_reads_the_old_layout_as_its_os(results, tmp_path):  # noqa: F811
    root = tmp_path / "results"
    old = copy.deepcopy(results)
    old["environment"]["platform"] = "Linux-6.8.0-x86_64"
    (root / "2026-08").mkdir(parents=True)
    (root / "2026-08" / "results.json").write_text(json.dumps(old))  # pre-M11 layout
    for os_id in ("linux", "windows"):
        (root / "2026-10" / os_id).mkdir(parents=True)
        (root / "2026-10" / os_id / "results.json").write_text(json.dumps(_on(results, os_id)))
    assert [m for m, _ in load_history(root, os_id="linux")] == ["2026-08", "2026-10"]
    assert [m for m, _ in load_history(root, os_id="windows")] == ["2026-10"]
    assert [m for m, _ in load_history(root, os_id="macos")] == []
    assert len(load_history(root, os_id=None)) == 3

    from pse_nlp_benchmarker.cli import latest_runs

    latest = latest_runs(root)
    assert {o: m for o, (m, _) in latest.items()} == {"linux": "2026-10", "windows": "2026-10"}

    # `latest --exclude` takes a comma-separated string: the OSes this run covered are skipped
    from pse_nlp_benchmarker.cli import main

    out = tmp_path / "prior"
    assert main(["latest", str(root), "--out", str(out), "--exclude", "linux,macos"]) == 0
    assert sorted(d.name for d in out.iterdir()) == ["windows"]


@pytest.mark.unit
def test_trends_leave_out_cold(results):  # noqa: F811
    with_cold = copy.deepcopy(results)
    with_cold["cases"].append(case("watertap.x", "cold", "base", GT, verified=False, status="max_iter"))
    a = trends([("2026-10", results)])["counts"][GT]
    b = trends([("2026-10", with_cold)])["counts"][GT]
    assert a == b


@pytest.mark.unit
def test_merge_refuses_mixed_os(tmp_path):
    from pse_nlp_benchmarker.merge import merge_shards

    shards = []
    for os_id in ("linux", "macos"):
        d = tmp_path / os_id
        d.mkdir()
        (d / "results.json").write_text(json.dumps({
            "schema_version": 1, "run_id": "r", "started_at": "t", "finished_at": "t",
            "settings": {"problems": ["test.toy"], "solvers": [GT], "tracks": ["square"], "steps": ["base"]},
            "environment": {"os": os_id}, "cases": []}))
        shards.append(d)
    with pytest.raises(SystemExit, match="more than one OS"):
        merge_shards(shards, tmp_path / "out")


@pytest.mark.unit
def test_cold_resets_only_free_variables():
    """Cold start: the square/base problem with each free variable back at its
    pre-initialization value; fixed values (the specifications) are kept."""
    import pyomo.environ as pyo

    from pse_nlp_benchmarker.worker import _reset_free_vars, _var_values

    m = pyo.ConcreteModel()
    m.spec = pyo.Var(initialize=1.0)
    m.x = pyo.Var([1, 2])
    m.x[1].set_value(0.5)
    before = _var_values(m)  # what the setup steps leave
    m.spec.fix(3.0)  # initialization fixes a specification ...
    m.x[1].set_value(7.0)  # ... and moves the free variables to a solved point
    m.x[2].set_value(8.0)
    m.extra = pyo.Var(initialize=2.0)  # not in the setup-step model: kept
    assert _reset_free_vars(m, before) == 2
    assert m.spec.value == 3.0 and m.spec.fixed
    assert m.x[1].value == 0.5 and m.x[2].value is None and m.extra.value == 2.0
