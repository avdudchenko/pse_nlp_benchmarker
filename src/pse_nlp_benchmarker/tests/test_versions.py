"""M8: version and result diff between two runs, the changes/trends pages, and the
issue body (exit criteria: two fixture runs that differ in one package version and a
few case outcomes are reported correctly)."""

import copy
import json

import pytest

from pse_nlp_benchmarker.report.build import SiteBuilder
from pse_nlp_benchmarker.report.data import Report
from pse_nlp_benchmarker.versions import (
    has_changes,
    issue_markdown,
    load_history,
    relevant_versions,
    result_diff,
    trends,
    version_diff,
)


def case(problem, track, step, solver, verified=True, iterations=10, status=None, scored=True):
    return {"case_id": f"{problem}/{track}/{step}/{solver}", "problem": problem, "track": track, "step": step,
            "solver": solver, "status": status or ("optimal" if verified else "infeasible"),
            "verified_solved": verified, "iterations": iterations, "wall_time_s": 1.0, "scored": scored,
            "retries": {"count": 0}, "options_check": {"ok": True}, "key_outputs": {}, "agreement": None,
            "verification": {}, "size": {}, "case_info": {}, "log_path": None, "worker_output_path": None}


ENV = {"python": "3.12.16", "git_sha": "abc123def4567890",
       "packages": {"pyomo": "6.11.0", "idaes-pse": "2.13.0", "watertap": "1.8.0", "pounce-solver": "0.20.0",
                    "pyomo-pounce": "0.20.0", "unopy": "0.4.17", "prommis": "1.1.0"},
       "executables": {"ipopt": {"version_output": "Ipopt 3.13.2"}, "pounce": {"resolved_build_id": "e0be4eec"}}}


def run(run_id, started, cases, env=ENV):
    return {"schema_version": 1, "run_id": run_id, "started_at": started, "finished_at": started,
            "settings": {"solvers": sorted({c["solver"] for c in cases})}, "environment": copy.deepcopy(env),
            "cases": cases}


@pytest.fixture
def two_runs():
    old_cases = [
        case("watertap.ro", "square", "base", "ipopt-watertap", iterations=10),
        case("watertap.ro", "square", "base", "pounce_v2", iterations=20),
        case("watertap.ro", "square", "large", "pounce_v2", verified=False, iterations=3000, status="max_iter"),
        case("watertap.ro", "optimize", "base", "ipopt_v2", iterations=100),
        case("watertap.ro", "optimize", "base", "uno_ipopt", iterations=50),
        case("watertap.ro", "optimize", "large", "uno_ipopt", iterations=60),
        case("watertap.gone", "square", "base", "ipopt-watertap"),
    ]
    new_cases = copy.deepcopy(old_cases[:-1]) + [case("prommis.new", "square", "base", "ipopt-watertap")]
    new_cases[2].update(verified_solved=True, status="optimal", iterations=80)   # pounce: newly solved
    new_cases[3].update(iterations=105)                                         # ipopt_v2: +5%, not a change
    new_cases[4].update(iterations=70)                                          # uno: +40% iterations
    new_cases[5].update(verified_solved=False, status="infeasible")             # uno: lost (no uno version change)
    env2 = copy.deepcopy(ENV)
    env2["packages"]["pounce-solver"] = "0.21.0"                                # the one version change
    return run("R1", "2026-11-01T06:00:00+00:00", old_cases), run("R2", "2026-12-01T06:00:00+00:00", new_cases, env2)


@pytest.mark.unit
def test_version_diff_lists_changed_packages_and_executables():
    env2 = copy.deepcopy(ENV)
    env2["packages"]["watertap"] = "1.9.0"
    env2["executables"]["ipopt"]["version_output"] = "Ipopt 3.14.0"
    env2["git_sha"] = "fffffffffffffffff"
    names = {v["name"]: (v["old"], v["new"]) for v in version_diff(ENV, env2)}
    assert names == {"watertap": ("1.8.0", "1.9.0"), "exe:ipopt": ("Ipopt 3.13.2", "Ipopt 3.14.0"),
                     "benchmarker": ("abc123def456", "ffffffffffff")}
    assert version_diff(ENV, copy.deepcopy(ENV)) == []


@pytest.mark.unit
def test_relevant_versions_by_solver_and_package():
    assert {"pounce-solver", "exe:pounce", "watertap"} <= relevant_versions("pounce_v2_presolve", "watertap.ro")
    assert "watertap" in relevant_versions("ipopt-watertap", "prommis.uky")   # WaterTAP's solver wrapper
    assert "prommis" in relevant_versions("ipopt_v2", "prommis.uky") and "unopy" not in relevant_versions("ipopt_v2", "x.y")


@pytest.mark.unit
def test_result_diff_flags_flips_iterations_and_tags(two_runs):
    old, new = two_runs
    d = result_diff(old, new)
    by = {c["case_id"]: c for c in d["changes"]}
    assert set(by) == {"watertap.ro/square/large/pounce_v2", "watertap.ro/optimize/base/uno_ipopt",
                       "watertap.ro/optimize/large/uno_ipopt"}
    pounce = by["watertap.ro/square/large/pounce_v2"]
    assert pounce["kind"] == "solved" and pounce["versions"] == ["pounce-solver"] and pounce["in_count_change"]
    assert by["watertap.ro/optimize/base/uno_ipopt"]["kind"] == "iterations"
    lost = by["watertap.ro/optimize/large/uno_ipopt"]
    assert lost["kind"] == "lost" and lost["versions"] == []        # nothing uno depends on changed: noise
    counts = {(r["solver"], r["track"]): r["delta"] for r in d["solver_counts"]}
    assert counts[("pounce_v2", "square")] == 1 and counts[("uno_ipopt", "optimize")] == -1
    assert counts[("ipopt_v2", "optimize")] == 0
    assert d["added"] == ["prommis.new/square/base/ipopt-watertap"]
    assert d["removed"] == ["watertap.gone/square/base/ipopt-watertap"]
    assert d["summary"] == {"solved": 1, "lost": 1, "iterations": 1, "untagged": 2, "added": 1, "removed": 1}
    assert has_changes(d)


@pytest.mark.unit
def test_iteration_drift_alone_is_not_an_issue(two_runs):
    old, _ = two_runs
    new = copy.deepcopy(old)
    new["cases"][4]["iterations"] = 90
    d = result_diff(old, new)
    assert d["summary"]["iterations"] == 1 and not has_changes(d)


@pytest.mark.unit
def test_issue_markdown_dry_run_content(two_runs):
    md = issue_markdown(result_diff(*two_runs), site_url="https://example.org/site/")
    assert "`R1`" in md and "`R2`" in md and "https://example.org/site/" in md
    assert "| pounce-solver | `0.20.0` | `0.21.0` |" in md
    assert "| `pounce_v2` | square | 1 | 2 | +1 |" in md
    assert "| `watertap.ro/square/large/pounce_v2` | solved | max_iter → optimal | pounce-solver |" in md
    assert "| `watertap.ro/optimize/large/uno_ipopt` | lost | optimal → infeasible | none (noise?) |" in md


@pytest.mark.unit
def test_history_and_trends(two_runs, tmp_path):
    old, new = two_runs
    for month, r in (("2026-11", old), ("2026-12", new)):
        (tmp_path / "results" / month).mkdir(parents=True)
        (tmp_path / "results" / month / "results.json").write_text(json.dumps(r))
    hist = load_history(tmp_path)
    assert [m for m, _ in hist] == ["2026-11", "2026-12"]
    assert [m for m, _ in load_history(tmp_path / "results", before="2026-12")] == ["2026-11"]
    t = trends(hist)
    assert t["months"] == ["2026-11", "2026-12"]
    assert t["counts"]["pounce_v2"] == [{"verified": 1, "n": 2}, {"verified": 2, "n": 2}]
    assert t["markers"] == [{"index": 1, "month": "2026-12",
                             "versions": [{"name": "pounce-solver", "label": "pounce-solver", "old": "0.20.0", "new": "0.21.0"}]}]


@pytest.mark.unit
def test_site_changes_and_trends_pages(two_runs, tmp_path):
    old, new = two_runs
    out = SiteBuilder(Report(new), tmp_path / "site", None, history=[("2026-11", old)]).build().parent
    changes = (out / "changes.html").read_text(encoding="utf-8")
    assert "pounce-solver" in changes and "0.21.0" in changes
    assert "watertap.ro/square/large/pounce_v2" in changes and "newly solved" in changes
    assert "watertap.ro/optimize/large/uno_ipopt" in changes and "none (likely noise)" in changes
    trends_html = (out / "trends.html").read_text(encoding="utf-8")
    assert "versions changed" in trends_html and "2026-11" in trends_html and "2026-12" in trends_html
    # no history: both pages explain why they are empty
    out2 = SiteBuilder(Report(new), tmp_path / "site2", None).build().parent
    assert "No earlier run" in (out2 / "changes.html").read_text(encoding="utf-8")
    assert "Only one run so far" in (out2 / "trends.html").read_text(encoding="utf-8")


@pytest.mark.unit
def test_coverage_changes_alone_are_not_result_changes(two_runs):
    """New problems or solvers (added cases) and dropped ones don't move solved counts."""
    old, _ = two_runs
    new = copy.deepcopy(old)
    new["cases"] = new["cases"][:-1] + [case("prommis.new", "square", "base", "ipopt_v2_ma57")]
    d = result_diff(old, new)
    assert d["summary"]["added"] == 1 and d["summary"]["removed"] == 1
    assert all(r["delta"] == 0 for r in d["solver_counts"]) and not has_changes(d)
