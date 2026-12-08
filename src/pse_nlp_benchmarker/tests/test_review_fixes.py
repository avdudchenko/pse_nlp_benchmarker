"""Regression tests for the code review fixes (2026-12-07), no solver needed."""

import json

import pytest

from pse_nlp_benchmarker.report.build import SiteBuilder
from pse_nlp_benchmarker.report.data import Report
from pse_nlp_benchmarker.runner import _agreement, score_group
from pse_nlp_benchmarker.tests.test_report import case, results  # noqa: F401  (fixture)

GT = "ipopt-watertap"


@pytest.mark.unit
def test_uninstalled_solver_is_not_a_failure(results):  # noqa: F811
    """A solver with no wheel on an OS (solver_unavailable) is left out of the rates."""
    results["cases"] += [case("watertap.x", "square", "base", "uno_ipopt", verified=False, status="solver_unavailable"),
                         case("watertap.x", "optimize", "base", "uno_ipopt", verified=False, status="solver_unavailable")]
    r = Report(results)
    row = next(x for x in r.solved_summary() if x["solver"] == "uno_ipopt")
    assert row["n"] == 0 and row["rate"] is None and row["unavailable"] == 2
    assert all(c["solver"] != "uno_ipopt" for c in r.scored())


@pytest.mark.unit
def test_matrix_track_filter_lists_tracks(results, tmp_path):  # noqa: F811
    SiteBuilder(Report(results), tmp_path, None).build()
    page = (tmp_path / "matrix.html").read_text(encoding="utf-8")
    assert "<option>square</option>" in page and "<option>optimize</option>" in page
    assert '"".join(' not in page  # no Python source in the page


@pytest.mark.unit
def test_os_switch_falls_back_to_index_for_a_missing_problem(results, tmp_path):  # noqa: F811
    lin = json.loads(json.dumps(results))
    lin["environment"]["os"] = "linux"
    win = json.loads(json.dumps(results))
    win["environment"]["os"] = "windows"
    win["cases"] = [c for c in win["cases"] if c["problem"] != "watertap.y"]
    runs = {"linux": Report(lin), "windows": Report(win)}
    SiteBuilder(runs["linux"], tmp_path / "linux", None, os_runs=runs).build()
    page = (tmp_path / "linux" / "problems" / "watertap.y.html").read_text(encoding="utf-8")
    assert 'value="../../windows/index.html"' in page
    page = (tmp_path / "linux" / "problems" / "watertap.x.html").read_text(encoding="utf-8")
    assert 'value="../../windows/problems/watertap.x.html"' in page


@pytest.mark.unit
def test_cold_without_reference_follows_the_step_rule():
    """No verified square/base reference: a cold group is scored if any solver verifies it."""
    g = [case("p.x", "cold", "base", GT, verified=False, status="max_iter"),
         case("p.x", "cold", "base", "ipopt_v2", verified=True)]
    score_group(g, 1e-4, step="cold", ground_truth=GT, reference=None)
    assert all(c["scored"] for c in g)
    assert g[0]["feasibility"]["evidence"] == "solved by ipopt_v2"


@pytest.mark.unit
def test_agreement_skips_outputs_the_reference_could_not_evaluate():
    c = case("p.x", "square", "base", "ipopt_v2", key_outputs={"a": 1.0, "b": 5.0})
    ag = _agreement(c, {"a": 1.0, "b": None}, None, GT, 1e-4)
    assert ag["agrees"] is True and set(ag["rel_diff"]) == {"a"}


@pytest.mark.unit
def test_exit_messages_map_to_statuses():
    from pse_nlp_benchmarker.solvers.ipopt_log import exit_status

    assert exit_status("Feasible point for square problem found.") == "optimal"
    assert exit_status("Feasible Point Found.") == "optimal"
    assert exit_status("Not Enough Degrees of Freedom.") == "infeasible"
    assert exit_status("Problem has too few degrees of freedom.") == "infeasible"
    assert exit_status("Presolve detected the feasible region is empty") == "infeasible"
    assert exit_status("Invalid number in NLP function or derivative detected.") == "solver_error"


@pytest.mark.unit
def test_termination_status_when_presolve_settles_the_problem():
    from pse_nlp_benchmarker.worker import _termination_status

    assert _termination_status("optimal") == "optimal"
    assert _termination_status("TerminationCondition.convergenceCriteriaSatisfied") == "optimal"
    assert _termination_status("provenInfeasible") == "infeasible"
    assert _termination_status("TerminationCondition.emptyModel") is None
    assert _termination_status(None) is None


@pytest.mark.unit
def test_pounce_second_opinion_ladder_is_counted(tmp_path):
    from pse_nlp_benchmarker.solvers.pounce import parse_pounce_report

    p = tmp_path / "r.json"
    p.write_text(json.dumps({
        "statistics": {"iteration_count": 16},
        "second_opinion": {"tried": ["feral_scaling=mc64", "mu_strategy=adaptive", "square_system_lm"],
                           "base_status": "Infeasible_Problem_Detected", "base_iteration_count": 16,
                           "rung_iteration_counts": [14, 44, 65], "total_iteration_count": 139,
                           "total_wallclock_secs": 0.06}}))
    rep = parse_pounce_report(p)
    assert [r["strategy"] for r in rep["retries"]] == [
        "second_opinion:feral_scaling=mc64", "second_opinion:mu_strategy=adaptive", "second_opinion:square_system_lm"]
    assert [r["retry_iterations"] for r in rep["retries"]] == [14, 44, 65]
    assert rep["total_iterations"] == 139


@pytest.mark.unit
def test_syntax_check_does_not_evaluate():
    from pse_nlp_benchmarker.problems.expr import check_syntax

    assert check_syntax("log({fs.a} - {fs.b})", "numeric") == ["fs.a", "fs.b"]
    assert check_syntax("{a} / ({b} - {c}) <= sqrt({d} - 2)", "relational") == ["a", "b", "c", "d"]


@pytest.mark.unit
def test_cache_key_follows_hook_code(monkeypatch):
    from pse_nlp_benchmarker.problems import load_problem
    from pse_nlp_benchmarker.state import cache

    hooked, plain = load_problem("idaes.hda_flash"), load_problem("watertap.ro_erd")
    assert cache._hooks_digest(plain) is None and cache._hooks_digest(hooked)
    before = cache.state_fingerprint(hooked, "initialized")
    monkeypatch.setattr(cache, "_hooks_digest", lambda cfg: "edited")
    assert cache.state_fingerprint(hooked, "initialized") != before
    plain_before = cache.state_fingerprint(plain, "initialized")
    monkeypatch.setattr(cache, "_base_versions", lambda: {"pyomo": "9.9", "idaes-pse": "9.9"})
    assert cache.state_fingerprint(plain, "initialized") != plain_before  # a Pyomo/IDAES upgrade rebuilds


@pytest.mark.unit
def test_problem_page_links_config_and_hooks():
    from pse_nlp_benchmarker.report.build import REPO_URL, source_links

    base = f"{REPO_URL}/blob/main/src/pse_nlp_benchmarker/problems/"
    assert source_links("prommis.diafiltration") == [
        ("Config", base + "configs/prommis/diafiltration.json"),
        ("Hooks (diafiltration.py)", base + "hooks/prommis/diafiltration.py")]
    assert source_links("watertap.ro_erd") == [("Config", base + "configs/watertap/ro_erd.json")]
    assert source_links("missing.problem") == []
