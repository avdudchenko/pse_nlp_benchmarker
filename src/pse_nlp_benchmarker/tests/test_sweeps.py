"""Option sweeps: definitions, variant adapters and options, diagnostics, analysis,
screening, CLI planning and the Options page (no solver)."""

import json
from pathlib import Path

import pytest

from pse_nlp_benchmarker.diagnostics import PUSH_INF_PR, push_moved, start_point_record
from pse_nlp_benchmarker.metrics import near_bounds
from pse_nlp_benchmarker.solvers.ipopt_log import parse_ipopt_log

pytestmark = pytest.mark.unit

ITER_LOG = """
This is POUNCE version 0.20.0, running with linear solver FERAL.

iter      objective   inf_pr   inf_du lg(mu)    ||d|| lg(rg) alpha_du alpha_pr  ls
   0  1.9801000e+00 3.00e+00 1.98e+00   -1.0 0.00e+00      - 0.00e+00 0.00e+00   0
   1  4.7580831e+00 1.39e-02 2.91e+00   -1.0 3.00e+00      - 2.54e-01 1.00e+00h  1

Number of Iterations....: 1

iter      objective   inf_pr   inf_du lg(mu)    ||d|| lg(rg) alpha_du alpha_pr  ls
   0  5.0000000e+00 9.00e+00 9.00e+00   -1.0 0.00e+00      - 0.00e+00 0.00e+00   0

Number of Iterations....: 0

EXIT: Optimal Solution Found.
"""


# ---------------------------------------------------------------------- diagnostics
def test_log_iteration_zero_is_the_first_attempt():
    log = parse_ipopt_log(ITER_LOG)
    assert (log.initial_objective, log.initial_inf_pr, log.initial_inf_du) == (1.9801, 3.0, 1.98)
    assert parse_ipopt_log("EXIT: Optimal Solution Found.").initial_inf_pr is None


def test_near_bounds_follows_ipopts_push_rule():
    inf = float("inf")
    # at a lower bound; 0.5% above a bound of 1; 2% above (outside the push); interior of a narrow box
    x = [0.0, 1.005, 1.02, 0.5, 3.0]
    xl = [0.0, 1.0, 1.0, 0.0, -inf]
    xu = [inf, inf, inf, 1.0, inf]
    assert near_bounds(x, xl, xu) == 2
    # a narrow box: the push is capped at frac * width, so the midpoint is never near
    assert near_bounds([0.5], [0.0], [1e-3 * 1000]) == 0
    assert near_bounds([0.0099], [0.0], [1.0]) == 1
    assert near_bounds([], [], []) == 0


def test_push_moved_compares_with_the_starts_own_residual():
    class Log:
        initial_inf_pr, initial_inf_du = 875.0, 1.0

    # watertap.oaro square/small (2026-12-15): start residual 0.045, iteration 0 at 875
    rec = start_point_record({"passed": False, "max_abs_residual": 0.045, "n_near_bounds": 50,
                              "method": "pynumero"}, Log())
    assert rec["start_feasible"] is False and rec["push_moved"] is True and rec["initial_inf_pr"] == 875.0
    assert push_moved({**rec, "initial_inf_pr": 1.92}) is False  # the same case with bound push 1e-8
    assert push_moved({**rec, "max_abs_residual": 999.9, "initial_inf_pr": 1000.0}) is False  # square/base
    assert push_moved({**rec, "n_near_bounds": 0}) is False  # nothing to push
    assert push_moved({**rec, "max_abs_residual": 0.0, "initial_inf_pr": PUSH_INF_PR / 10}) is False
    assert push_moved({**rec, "max_abs_residual": None}) is None
    assert start_point_record(None, None, error="boom")["push_moved"] is None


# ---------------------------------------------------------------------- definitions
def test_every_shipped_sweep_loads_and_resolves():
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.solvers.options import expected_for
    from pse_nlp_benchmarker.sweeps import load_sweeps

    sweeps = load_sweeps()
    assert {"bound_push", "tolerances", "linear_algebra", "scaling", "objective_scaling", "barrier",
            "globalization"} <= set(sweeps)
    for s in sweeps.values():
        assert s.base == ("ipopt_v2_presolve", "pounce_v2_presolve")
        for vid in s.variant_ids():
            a = get_adapter(vid)
            base, tag = vid.split("+", 1)
            assert a.id == vid and a.variant["of"] == base and a.variant["tag"] == tag
            assert a.presolve is True  # inherited from the base
            assert expected_for(vid)[0] is not None


def test_yaml_values_are_coerced():
    from pse_nlp_benchmarker.sweeps import get_sweep

    bp = get_sweep("bound_push").variants
    assert bp["bp_1e-8"].options["bound_push"] == 1e-8
    assert bp["ws_1e-8"].options["warm_start_init_point"] == "yes"  # a bare YAML yes, back to the word
    assert bp["bp_1e-8+mu_1e-6"].options == {**bp["bp_1e-8"].options, "mu_init": 1e-6}  # extends
    assert bp["ws_1e-8+recenter_none"].only == ("pounce_v2_presolve",)
    glob = get_sweep("globalization").variants
    assert glob["second_opinion_off"].options == {"second_opinion": "off"}
    assert get_sweep("scaling").variants["maxgrad_10"].options["nlp_scaling_max_gradient"] == 10


def test_parse_errors(tmp_path):
    from pse_nlp_benchmarker.sweeps import SweepError, _parse

    ok = {"id": "x", "base": ["ipopt_v2_presolve"], "variants": {"a": {"options": {"tol": "1e-6"}}}}
    assert _parse(ok, "x").variants["a"].options == {"tol": 1e-6}
    with pytest.raises(SweepError, match="file name"):
        _parse(ok, "y")
    with pytest.raises(SweepError, match="defined earlier"):
        _parse({**ok, "variants": {"b": {"extends": "a", "options": {"tol": 1}}}}, "x")
    with pytest.raises(SweepError, match="not bases"):
        _parse({**ok, "variants": {"a": {"only": ["pounce_v2"], "options": {"tol": 1}}}}, "x")
    with pytest.raises(SweepError, match="no options"):
        _parse({**ok, "variants": {"a": {}}}, "x")
    with pytest.raises(SweepError, match="unknown keys"):
        _parse({**ok, "variants": {"a": {"option": {"tol": 1}}}}, "x")


def test_split_and_resolve_errors():
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.sweeps import SweepError, find_variant, split_id

    assert split_id("ipopt_v2_presolve+bp_1e-8+mu_1e-6") == ("ipopt_v2_presolve", "bp_1e-8+mu_1e-6")
    assert split_id("ipopt_v2") == ("ipopt_v2", None)
    with pytest.raises(SweepError, match="does not apply"):
        find_variant("ipopt_v2_presolve+ws_1e-8+recenter_none")  # Pounce only
    with pytest.raises(SweepError, match="does not apply"):
        find_variant("ipopt_v2+bp_1e-8")  # not a base of the sweep
    with pytest.raises(KeyError):
        get_adapter("ipopt_v2_presolve+no_such_tag")
    with pytest.raises(KeyError):
        get_adapter("no_such_base+bp_1e-8")


def test_variant_adapter_options_and_check():
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.solvers.options import EXPECTED_SOLVER_OPTIONS, check_options

    vid = "ipopt_v2_presolve+brf_1e-8"
    a = get_adapter(vid)
    assert a.options == {"bound_relax_factor": 1e-8, "honor_original_bounds": "yes"}
    assert get_adapter(vid) is a  # cached
    eff = {**EXPECTED_SOLVER_OPTIONS["ipopt_v2_presolve"], "bound_relax_factor": 1e-8, "honor_original_bounds": "yes"}
    writer = {"scale_model": True, "linear_presolve": True, "skip_trivial_constraints": True}
    assert check_options(vid, eff, writer, "ma27")["ok"]
    bad = check_options(vid, EXPECTED_SOLVER_OPTIONS["ipopt_v2_presolve"], writer, "ma27")
    assert not bad["ok"] and any("bound_relax_factor" in m for m in bad["mismatches"])
    # Pounce: the variant's own option is expected, the base's retries too
    pv = "pounce_v2_presolve+l1_fallback"
    eff = {**EXPECTED_SOLVER_OPTIONS["pounce_v2_presolve"], "l1_fallback_on_restoration_failure": "yes"}
    assert check_options(pv, eff, writer, "FERAL")["ok"]


# ---------------------------------------------------------------------- analysis
def _case(problem, track, step, solver, verified=True, iterations=10, scored=True, agrees=None, moved=None):
    return {"problem": problem, "track": track, "step": step, "solver": solver, "verified_solved": verified,
            "iterations": iterations, "scored": scored, "status": "optimal" if verified else "max_iter",
            "agreement": None if agrees is None else {"agrees": agrees},
            "start_point": None if moved is None else {"push_moved": moved}}


BASE, V1, V2 = "ipopt_v2_presolve", "ipopt_v2_presolve+bp_1e-8", "ipopt_v2_presolve+mu_1e-6"


@pytest.fixture
def sweep_cases():
    c = []
    # p/square/base: base 100 iterations (moved), both variants 10 (V1 not moved)
    c += [_case("p", "square", "base", BASE, iterations=100, moved=True),
          _case("p", "square", "base", V1, iterations=10, moved=False),
          _case("p", "square", "base", V2, iterations=10, moved=True)]
    # p/square/large: base fails, V1 solves, V2 fails
    c += [_case("p", "square", "large", BASE, verified=False), _case("p", "square", "large", V1),
          _case("p", "square", "large", V2, verified=False)]
    # p/optimize/base: base solves; V1 solves to a different solution; V2 fails
    c += [_case("p", "optimize", "base", BASE, agrees=True), _case("p", "optimize", "base", V1, agrees=False),
          _case("p", "optimize", "base", V2, verified=False)]
    # p/cold/base: base solves, V1 fails (cold loss), V2 solves
    c += [_case("p", "cold", "base", BASE), _case("p", "cold", "base", V1, verified=False), _case("p", "cold", "base", V2)]
    # unscored group: ignored
    c += [_case("q", "square", "base", BASE, verified=False, scored=False), _case("q", "square", "base", V1, scored=False)]
    return c


def test_variant_effect(sweep_cases):
    from pse_nlp_benchmarker.sweeps.analysis import variant_effect

    e = variant_effect(sweep_cases, V1)
    i, c = e["initialized"], e["cold"]
    assert e["base"] == BASE
    assert (i["n"], i["both"], i["gained"], i["lost"], i["neither"]) == (3, 2, 1, 0, 0)
    assert i["gained_cases"] == ["p/square/large"]
    assert i["new_disagreements"] == 1 and (i["push_moved_base"], i["push_moved_variant"]) == (1, 0)
    assert i["geomean_iteration_ratio"] == pytest.approx((0.1 * 1.0) ** 0.5)
    assert (c["gained"], c["lost"]) == (0, 1)
    assert e["passes_rule"] is False  # a new disagreement, and a net cold loss


def test_rule_rank_select_verdict(sweep_cases):
    from pse_nlp_benchmarker.sweeps.analysis import passes_rule, rank, select_top, variant_effect, variants_in, verdict

    assert variants_in(sweep_cases) == [V1, V2]
    effects = rank(sweep_cases)
    assert [e["variant"] for e in effects] == [V1, V2]  # V1 nets +1, V2 nets -1
    assert select_top(effects, 3) == [V1]  # V2 gains nothing
    good = variant_effect(sweep_cases, V1)
    good["initialized"]["new_disagreements"] = 0
    good["cold"]["lost"] = 0
    assert passes_rule(good)
    good["passes_rule"] = True
    assert verdict({"linux": good, "macos": good, "windows": good}) == "promote"
    assert verdict({"linux": good}) == "provisional"
    assert verdict({"linux": good, "macos": variant_effect(sweep_cases, V2)}) == "no"
    assert verdict({}) == "no"


# ---------------------------------------------------------------------- screening and CLI
def _write_run(d: Path, cases, os_id="linux", logs=None):
    d.mkdir(parents=True, exist_ok=True)
    for rel, text in (logs or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text, encoding="utf-8")
    results = {"schema_version": 1, "run_id": "T", "started_at": "t0", "finished_at": "t1",
               "settings": {"solvers": sorted({c["solver"] for c in cases}), "tracks": ["square"], "problems": [],
                            "time_limit_s": 1, "residual_tol": 1e-6},
               "environment": {"os": os_id, "packages": {}, "executables": {}}, "cases": cases}
    (d / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return d


def test_screen_candidates_from_logs_and_start_points(tmp_path):
    from pse_nlp_benchmarker.sweeps.screening import screen_candidates

    moved_log = "   0  0.0000000e+00 1.00e+05 1.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0\n"
    still_log = "   0  0.0000000e+00 1.00e-09 1.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0\n"
    cases = [
        # costly: moved, 300 iterations
        {**_case("a", "square", "base", BASE, iterations=300), "log_path": "a.log"},
        # moved but cheap, and no failures: not in the push set
        {**_case("b", "square", "base", BASE, iterations=5), "log_path": "b.log"},
        # not moved; fails a step: in the failures set
        {**_case("c", "square", "base", BASE, iterations=5), "log_path": "c.log"},
        _case("c", "square", "large", BASE, verified=False),
        # a recorded start point wins over the log
        {**_case("d", "optimize", "base", BASE, verified=False), "start_point": {"push_moved": True, "initial_inf_pr": 9.0}},
        # cold failures are listed apart; other solvers are ignored
        _case("e", "cold", "base", BASE, verified=False), _case("a", "square", "base", "ipopt-watertap", verified=False),
    ]
    run = _write_run(tmp_path / "run", cases, logs={"a.log": moved_log, "b.log": moved_log, "c.log": still_log})
    cand = screen_candidates([run], [BASE])
    assert cand["moved"] == ["a", "b", "d"]
    assert cand["push"] == ["a", "d"]
    assert cand["failures"] == ["c", "d"] and cand["cold_failures"] == ["e"]
    assert cand["problems"]["d"]["moved"][0]["source"] == "start_point"


def test_sweep_plan_cli(tmp_path, capsys):
    from pse_nlp_benchmarker.cli import main
    from pse_nlp_benchmarker.sweeps import get_sweep

    assert main(["sweep", "plan", "bound_push", "--stage", "screen"]) == 0
    plan = json.loads(capsys.readouterr().out)
    sweep = get_sweep("bound_push")
    assert plan["problems"] == list(sweep.screen)
    assert plan["solvers"][:2] == list(sweep.base) and len(plan["variants"]) == len(sweep.variant_ids())
    assert plan["tracks"] == ["square", "optimize", "cold"]

    # confirm from a screen run: the best per base that gained something
    screen = _write_run(tmp_path / "screen", [
        _case("p", "square", "large", BASE, verified=False), _case("p", "square", "large", V1),
        _case("p", "square", "large", V2, verified=False)])
    assert main(["sweep", "plan", "bound_push", "--stage", "confirm", "--from-screen", str(screen)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["variants"] == [V1] and plan["solvers"] == [BASE, V1]

    assert main(["sweep", "plan", "bound_push", "--ids", "pounce_v2_presolve+ws_1e-8+recenter_none"]) == 0
    assert json.loads(capsys.readouterr().out)["solvers"] == ["pounce_v2_presolve", "pounce_v2_presolve+ws_1e-8+recenter_none"]
    with pytest.raises(SystemExit):
        main(["sweep", "plan", "bound_push", "--stage", "confirm"])  # needs variants or a screen run
    with pytest.raises(SystemExit):
        main(["sweep", "plan", "bound_push", "--ids", "ipopt_v2_presolve+maxgrad_10"])  # another sweep's


def test_sweep_rank_cli(sweep_cases, tmp_path, capsys):
    from pse_nlp_benchmarker.cli import main

    run = _write_run(tmp_path / "linux", sweep_cases)
    out = tmp_path / "rank.json"
    assert main(["sweep", "rank", str(run), "--top", "2", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert V1 in text and "Promotion verdict" in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["top"] == [V1] and data["verdicts"][V1] == "no"


# ---------------------------------------------------------------------- report
def test_report_family_of_a_variant():
    from pse_nlp_benchmarker.report.data import family_and_variant, family_label, solver_id, solver_sort_key

    assert family_and_variant(V1) == ("ipopt_v2+bp_1e-8", "presolve")
    assert family_and_variant("pounce_v2+x") == ("pounce_v2+x", "main")
    assert solver_id("ipopt_v2+bp_1e-8", "presolve") == V1 and solver_id("ipopt_v2", "main") == "ipopt_v2"
    assert family_label("ipopt_v2+bp_1e-8") == "Ipopt v2 +bp_1e-8"
    order = sorted([V1, "pounce_v2_presolve", BASE, "ipopt_v2"], key=solver_sort_key)
    assert order == ["ipopt_v2", BASE, V1, "pounce_v2_presolve"]  # a variant right after its base family


def test_options_page(sweep_cases, tmp_path):
    from pse_nlp_benchmarker.report.build import SiteBuilder
    from pse_nlp_benchmarker.report.data import Report, load_sweep_runs

    gt = "ipopt-watertap"
    main_cases = [dict(c, case_id=f"{c['problem']}/{c['track']}/{c['step']}/{c['solver']}", retries={"count": 0},
                       options_check={"ok": True}, wall_time_s=1.0, key_outputs={}, case_info={}, log_path=None,
                       worker_output_path=None, error=None, verification={}, size={}, objective=None)
                  for c in sweep_cases if c["solver"] in (BASE, V1)]
    main_cases += [dict(main_cases[0], solver=gt, case_id="p/square/base/" + gt)]
    results = {"schema_version": 1, "run_id": "MAIN", "started_at": "t0", "finished_at": "t1",
               "settings": {"solvers": [gt, BASE, V1]}, "environment": {"os": "linux", "packages": {}, "executables": {}},
               "cases": main_cases}
    sweeps_root = tmp_path / "sweeps"
    _write_run(sweeps_root / "bound_push" / "screen" / "linux", main_cases + [
        dict(c, case_id="x") for c in sweep_cases if c["solver"] == V2])
    runs = load_sweep_runs(sweeps_root)
    assert set(runs) == {"bound_push"} and set(runs["bound_push"]["screen"]) == {"linux"}
    assert load_sweep_runs(tmp_path / "missing") == {}

    SiteBuilder(Report(results), tmp_path / "site", None, sweep_runs=runs).build()
    page = (tmp_path / "site" / "options.html").read_text(encoding="utf-8")
    assert "In the monthly run" in page and "bp_1e-8" in page  # V1 is in the main run
    assert 'id="sweep-bound_push"' in page and "Stage: <strong>screen</strong>" in page
    assert "mu_1e-6" in page  # V2, from the sweep run
    assert "Not run yet" in page  # every other sweep
    assert 'href="options.html"' in (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    solvers = (tmp_path / "site" / "solvers.html").read_text(encoding="utf-8")
    assert "Option variant <code>bp_1e-8</code>" in solvers


def test_sweep_matrix_all_screen_covers_every_sweep():
    from pse_nlp_benchmarker.cli import sweep_matrix
    from pse_nlp_benchmarker.sweeps import load_sweeps

    m = sweep_matrix("all", "screen")
    assert m["sweeps"] == list(load_sweeps())
    assert {j["os"] for j in m["jobs"]} == {"linux"}
    for s in load_sweeps().values():
        mine = [j for j in m["jobs"] if j["sweep"] == s.id]
        assert [j["problem"] for j in mine] == list(s.screen)
        assert mine[0]["variants"] == ",".join(s.variant_ids())
    assert {(x["sweep"], x["os"]) for x in m["merges"]} == {(s, "linux") for s in load_sweeps()}


def test_sweep_matrix_routes_variants_to_their_sweep():
    from pse_nlp_benchmarker.cli import sweep_matrix

    m = sweep_matrix("all", "screen", variants="bp_1e-8,ipopt_v2_presolve+tol_1e-6", oses="linux,windows")
    assert m["sweeps"] == ["bound_push", "tolerances"]
    by = {j["sweep"]: j["variants"] for j in m["jobs"]}
    assert by["tolerances"] == "ipopt_v2_presolve+tol_1e-6"
    assert by["bound_push"] == "ipopt_v2_presolve+bp_1e-8,pounce_v2_presolve+bp_1e-8"
    assert {j["os"] for j in m["jobs"]} == {"linux", "windows"}
    with pytest.raises(SystemExit, match="not in the selected sweeps"):
        sweep_matrix("bound_push", "screen", variants="tol_1e-6")


def test_sweep_matrix_confirm_skips_sweeps_without_screen_run(tmp_path):
    from pse_nlp_benchmarker.cli import sweep_matrix

    with pytest.raises(SystemExit, match="nothing to run"):
        sweep_matrix("all", "confirm", screen_root=str(tmp_path))
    with pytest.raises(SystemExit, match="unknown sweep"):
        sweep_matrix("bound_push,nope", "screen")
    with pytest.raises(SystemExit, match="unknown OS"):
        sweep_matrix("all", "screen", oses="beos")


def test_sweep_matrix_enforces_job_limit(monkeypatch):
    from pse_nlp_benchmarker import cli

    monkeypatch.setattr(cli, "MAX_MATRIX_JOBS", 10)
    with pytest.raises(SystemExit, match="matrix limit"):
        cli.sweep_matrix("all", "screen")
