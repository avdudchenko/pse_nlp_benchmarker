"""Report data layer and site builder, on a hand-built results fixture (no solver)."""

import html
import json
import math
import re

import pytest

from pse_nlp_benchmarker.report.build import SiteBuilder
from pse_nlp_benchmarker.report.data import Report, cell_state, family_and_variant, family_slots


def case(problem, track, step, solver, verified=True, iterations=10, wall=1.0, status=None, scored=True,
         retries=None, key_outputs=None):
    return {
        "case_id": f"{problem}/{track}/{step}/{solver}", "problem": problem, "track": track, "step": step,
        "solver": solver, "status": status or ("optimal" if verified else "infeasible"), "verified_solved": verified,
        "iterations": iterations, "wall_time_s": wall, "scored": scored,
        "retries": retries or {"count": 0, "strategies": [], "iterations_per_attempt": [iterations]},
        "options_check": {"ok": True}, "error": None, "key_outputs": key_outputs or {}, "agreement": None,
        "verification": {"max_rel_residual": 1e-12}, "size": {"n_vars": 5, "n_cons": 5, "nnz_jac": 9},
        "case_info": {"step": None}, "log_path": None, "worker_output_path": None, "objective": None,
    }


@pytest.fixture
def results():
    gt, a, b = "ipopt-watertap", "ipopt_v2", "ipopt_v2_presolve"
    cases = [
        # case 1: gt 10, v2 20, presolve 10
        case("watertap.x", "square", "base", gt, iterations=10, wall=1.0),
        case("watertap.x", "square", "base", a, iterations=20, wall=1.2),
        case("watertap.x", "square", "base", b, iterations=10, wall=4.0),
        # case 2: gt 20, v2 10, presolve fails
        case("watertap.x", "optimize", "base", gt, iterations=20, wall=2.0),
        case("watertap.x", "optimize", "base", a, iterations=10, wall=1.0),
        case("watertap.x", "optimize", "base", b, verified=False, iterations=3000, status="max_iter"),
        # case 3: v2 claims optimal but fails verification
        case("watertap.x", "optimize", "large", gt, iterations=30, wall=3.0),
        case("watertap.x", "optimize", "large", a, verified=False, iterations=40, status="optimal"),
        case("watertap.x", "optimize", "large", b, iterations=15, wall=3.0),
        # case 4: ground truth failed -> unscored for everyone
        case("watertap.y", "square", "large", gt, verified=False, scored=False, status="infeasible"),
        case("watertap.y", "square", "large", a, verified=True, scored=False),
        case("watertap.y", "square", "large", b, verified=False, scored=False),
        # a Pounce case with a retry
        case("watertap.x", "square", "base", "pounce_v2", iterations=12,
             retries={"count": 1, "strategies": ["mu_strategy_fallback"], "promoted": True,
                      "iterations_per_attempt": [5, 7]}),
        # an untrusted label that must be escaped everywhere
        case("watertap.x", "square", "base", "<script>alert(1)</script>", iterations=11),
    ]
    return {
        "schema_version": 1, "run_id": "TEST", "started_at": "t0", "finished_at": "t1",
        "settings": {"solvers": [gt, a, b, "pounce_v2"],
                     "excluded": [{"problem": "watertap.excluded_one", "reason": "needs <dynamic> solve"}]},
        "environment": {"packages": {"pyomo": "6.11.0"}, "executables": {}}, "cases": cases,
    }


@pytest.mark.unit
def test_family_variant_and_slots():
    assert family_and_variant("ipopt_v2_presolve") == ("ipopt_v2", "presolve")
    assert family_and_variant("uno_filtersqp_wtscale") == ("uno_filtersqp", "wtscale")
    assert family_and_variant("ipopt-watertap") == ("ipopt-watertap", "main")
    assert family_and_variant("ipopt_v2_mumps_presolve") == ("ipopt_v2_mumps", "presolve")
    slots = family_slots(["ipopt-watertap", "pounce_v2", "ipopt_v2_ma97", "brand_new_solver"])
    assert slots["ipopt-watertap"] == 1 and slots["pounce_v2"] == 3 and slots["ipopt_v2_ma97"] == 7
    # the 8 known families fill the palette; any other family is neutral "other", never cycled
    assert slots["brand_new_solver"] == 0


@pytest.mark.unit
def test_cell_states(results):
    by = {c["case_id"]: c for c in results["cases"]}
    assert cell_state(by["watertap.x/square/base/ipopt_v2"]) == "verified"
    assert cell_state(by["watertap.x/optimize/large/ipopt_v2"]) == "unverified"
    assert cell_state(by["watertap.x/optimize/base/ipopt_v2_presolve"]) == "failed"
    assert cell_state(by["watertap.y/square/large/ipopt_v2"]) == "unscored"


@pytest.mark.unit
def test_solved_summary_excludes_unscored(results):
    rows = {x["solver"]: x for x in Report(results).solved_summary()}
    assert (rows["ipopt_v2"]["verified"], rows["ipopt_v2"]["n"]) == (2, 3)
    assert rows["ipopt_v2"]["claimed_but_unverified"] == 1
    assert (rows["ipopt_v2_presolve"]["verified"], rows["ipopt_v2_presolve"]["n"]) == (2, 3)
    assert rows["ipopt_v2_presolve"]["failures"] == {"max_iter": 1}


@pytest.mark.unit
def test_iteration_profile_by_hand(results):
    # scored cases 1-3, solvers v2 and presolve:
    #   v2:       [20, 10, inf]  -> ratios [2, 1, inf]
    #   presolve: [10, inf, 15]  -> ratios [1, inf, 1]
    prof = Report(results).profile(["ipopt_v2", "ipopt_v2_presolve"], "iterations")
    assert prof["n_cases"] == 3
    v2, ps = prof["series"]["ipopt_v2"], prof["series"]["ipopt_v2_presolve"]
    assert v2["points"] == [[1.0, pytest.approx(1 / 3)], [2.0, pytest.approx(2 / 3)]]
    assert ps["points"] == [[1.0, pytest.approx(2 / 3)]]
    assert v2["rho_at_1"] == pytest.approx(1 / 3) and ps["rho_at_1"] == pytest.approx(2 / 3)
    assert (v2["solved"], v2["n"]) == (2, 3)


@pytest.mark.unit
def test_time_profile_tie_threshold(results):
    # case 1 times: v2 1.2, gt 1.0 -> ratio 1.2 < 1.5 counts as a tie (1.0)
    prof = Report(results).profile(["ipopt-watertap", "ipopt_v2"], "time", tie=1.5)
    assert prof["series"]["ipopt_v2"]["points"][0] == [1.0, pytest.approx(2 / 3)]
    raw = Report(results).profile(["ipopt-watertap", "ipopt_v2"], "time", tie=1.0)
    assert raw["series"]["ipopt_v2"]["rho_at_1"] == pytest.approx(1 / 3)


@pytest.mark.unit
def test_pair_effect(results):
    p = Report(results).pair_effect("ipopt_v2", "presolve")
    assert (p["both"], p["only_main"], p["only_variant"], p["neither"]) == (1, 1, 1, 0)
    assert p["median_iteration_ratio"] == pytest.approx(0.5)  # 10 / 20 on case 1
    assert Report(results).pair_effect("pounce_v2", "presolve") is None


@pytest.mark.unit
def test_retry_summary(results):
    (row,) = Report(results).retry_summary()
    assert row["with_retries"] == 1 and row["promoted"] == 1 and row["extra_iterations"] == 5
    assert row["first_attempt_verified"] == 0 and row["strategies"] == {"mu_strategy_fallback": 1}


@pytest.mark.unit
def test_step_robustness(results):
    s = Report(results).step_robustness("main", track="optimize")
    assert s["ipopt_v2"] == [1.0, None, None, 0.0]  # base solved, large claimed-but-unverified


@pytest.mark.unit
def test_site_builds_and_escapes(results, tmp_path):
    index = SiteBuilder(Report(results), tmp_path / "site", None).build()
    site = tmp_path / "site"
    for page in ("index.html", "steps.html", "presolve.html", "hard.html", "retries.html", "matrix.html", "environment.html",
                 "problems/watertap.x.html", "problems/watertap.y.html", "assets/style.css", "assets/app.js",
                 "data/results.json"):
        assert (site / page).exists(), page
    text = index.read_text(encoding="utf-8")
    assert "2/3 (67%)" in text  # ipopt_v2 verified-solved rate
    assert "Wall-clock times can be inaccurate" in text
    assert "Excluded flowsheets (1)" in text and "watertap.excluded_one" in text
    assert "needs &lt;dynamic&gt; solve" in text  # reasons are escaped too
    assert 'href="problems/watertap.y.html"' in text  # coverage table links each problem
    for page in site.rglob("*.html"):
        body = page.read_text(encoding="utf-8")
        assert "<script>alert(1)</script>" not in body, page  # untrusted label escaped
    # chart data embedded in attributes is valid JSON after unescaping
    for m in re.finditer(r'data-chart="([^"]*)"', text):
        data = json.loads(html.unescape(m.group(1)))
        assert data["type"] in ("profile", "category") and data["series"]
    matrix = (site / "matrix.html").read_text(encoding="utf-8")
    assert matrix.count("<tr data-row") == 4 and 'class="state unverified"' in matrix
    assert 'class="state unscored"' in matrix
    retries = (site / "retries.html").read_text(encoding="utf-8")
    assert "mu_strategy_fallback" in retries and "5 + 7" in retries


@pytest.mark.unit
def test_about_and_solver_pages(results, tmp_path):
    c = results["cases"][1]  # ipopt_v2 square/base: recorded options and writer config
    c["options"] = {"effective": {"tol": 1e-8, "linear_solver": "ma27", "output_file": "/x/solver.log"},
                    "writer_config": {"scale_model": True, "linear_presolve": False}, "scaling_mode": "gradient-based"}
    c["options_check"] = {"ok": True, "checked": True}
    c["solver_info"] = {"name": "ipopt", "version": "3.13.2", "linear_solver": "ma27"}
    results["settings"].update(time_limit_s=900.0, residual_tol=1e-6, residual_abs_floor=1e-8, residual_abs_tol=1e-10,
                               ground_truth={"watertap.y": "ipopt_v2_presolve"})
    SiteBuilder(Report(results), tmp_path / "site", None).build()
    about = (tmp_path / "site" / "about.html").read_text(encoding="utf-8")
    assert "900 s" in about and "1e-06" in about and 'href="solvers.html"' in about
    assert "<code>ipopt_v2_presolve</code></td><td class=num>1" in about  # per-problem ground truths
    solvers = (tmp_path / "site" / "solvers.html").read_text(encoding="utf-8")
    assert 'id="fam-ipopt_v2"' in solvers and 'id="fam-pounce_v2"' in solvers
    assert "<code>linear_solver</code></td><td><code>ma27</code>" in solvers
    assert "output_file" not in solvers  # instrumentation options left out
    assert "ground truth: 1 problems" in solvers and "Ground truth for: watertap.y" in solvers
    assert "<td class=num>1/1</td>" in solvers  # options check count


@pytest.mark.unit
def test_hard_cases(results):
    # mark watertap.x/optimize/large as a hard case proven by continuation
    for c in results["cases"]:
        if c["case_id"].startswith("watertap.x/optimize/large/"):
            c["feasibility"] = {"evidence": "continuation", "ground_truth_direct": False,
                                "continuation": {"solves": 7, "status": "feasible"}}
    rep = Report(results)
    assert rep.hard_keys() == [("watertap.x", "optimize", "large")]
    summ = {x["solver"]: x for x in rep.hard_summary()}
    assert summ["ipopt_v2_presolve"]["solved"] == 1 and summ["ipopt_v2"]["solved"] == 0
    assert "ipopt-watertap" not in summ


@pytest.mark.unit
def test_report_cli(results, tmp_path):
    from pse_nlp_benchmarker.cli import main

    run = tmp_path / "run"
    run.mkdir()
    (run / "results.json").write_text(json.dumps(results))
    assert main(["report", str(run), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "index.html").exists()


@pytest.mark.unit
def test_package_breakdown(results, tmp_path):
    gt = "ipopt-watertap"
    results["cases"] += [case("prommis.p", "square", "base", gt, iterations=7),
                         case("prommis.p", "square", "base", "ipopt_v2", verified=False, iterations=99)]
    results["settings"]["ground_truth"] = {"prommis.p": "ipopt_v2_presolve"}
    r = Report(results)
    assert r.packages == ["watertap", "prommis"]
    assert r.ground_truth("prommis.p") == "ipopt_v2_presolve" and r.ground_truth("watertap.x") == gt
    pr = {x["solver"]: x for x in r.solved_summary("prommis")}
    assert (pr[gt]["verified"], pr[gt]["n"]) == (1, 1)
    assert (pr["ipopt_v2"]["verified"], pr["ipopt_v2"]["n"]) == (0, 1)
    assert pr["pounce_v2"]["n"] == 0
    index = SiteBuilder(r, tmp_path / "site", None).build().read_text(encoding="utf-8")
    # one chart set, switched by the Problems selector; no per-package tables or charts
    assert "Verified-solved rate by package" not in index and "pkg-bars" not in index
    assert '<select data-scope-select="package">' in index and 'data-scope-select="start"' not in index  # no cold cases
    assert '<div data-scope-block data-package="prommis" data-start="initialized">' in index
    assert 'id="solved-bars-initialized-all"' in index and 'id="solved-bars-initialized-prommis"' in index
    assert 'id="prof-it-main-initialized-all-t"' in index and 'id="prof-it-main-initialized-prommis-t"' in index
    # package-only profile counts just that package's cases
    assert r.profile([gt, "ipopt_v2"], package="prommis")["n_cases"] == 1
    assert "<th>Ground truth</th>" in index and "<code>ipopt_v2_presolve</code>" in index
