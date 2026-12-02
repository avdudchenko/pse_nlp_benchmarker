"""Pounce / Uno result parsing (no solver needed)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from pse_nlp_benchmarker.solvers.ipopt_log import parse_ipopt_log
from pse_nlp_benchmarker.solvers.pounce import parse_pounce_report
from pse_nlp_benchmarker.worker import _retries

DATA = Path(__file__).parent / "data"

# Pounce stdout for a solve whose first attempt hit max_iter and mu_strategy_fallback
# re-solved it (two statistics blocks, one final EXIT).
POUNCE_RETRY_LOG = """
This is POUNCE version 0.19.0, running with linear solver FERAL.

List of user-set options:

acceptable_constr_viol_tol 1.000000000000000021e-8 (used)
bound_relax_factor 0.000000000000000000e0 (used)
honor_original_bounds no (notused)
linear_solver feral (used)
max_iter 5 (used)
mu_strategy_fallback yes (used)
tol 1.000000000000000021e-8 (used)
Number of nonzeros in equality constraint Jacobian...:      289

Number of Iterations....: 5

Total seconds in POUNCE                              = 0.010

Number of Iterations....: 5

Total seconds in POUNCE                              = 0.012

EXIT: Maximum Number of Iterations Exceeded.

POUNCE 0.19.0: Maximum Number of Iterations Exceeded.
"""


@pytest.mark.unit
def test_pounce_log_with_retry():
    log = parse_ipopt_log(POUNCE_RETRY_LOG)
    assert (log.solver, log.version, log.linear_solver) == ("POUNCE", "0.19.0", "FERAL")
    assert log.iterations_per_attempt == [5, 5] and log.iterations == 10 and log.attempts == 2
    assert log.status == "max_iter"
    assert log.solver_time_s == pytest.approx(0.022)
    assert log.user_options["tol"] == pytest.approx(1e-8) and log.user_options["max_iter"] == 5
    assert log.user_options["honor_original_bounds"] == "no"
    assert log.unused_options == ["honor_original_bounds"]


@pytest.mark.unit
def test_pounce_report_retry_records():
    rep = parse_pounce_report(DATA / "pounce_report_retry.json")
    assert rep["schema"] == "pounce.solve-report/v1"
    assert rep["linear_solver"] == "feral" and rep["iteration_count_final_attempt"] == 5
    (r,) = rep["retries"]
    assert r["strategy"] == "mu_strategy_fallback" and r["promoted"] is False
    assert (r["base_iterations"], r["retry_iterations"]) == (5, 5)


@pytest.mark.unit
def test_retries_summary_prefers_report_and_counts_attempts_from_log():
    log = parse_ipopt_log(POUNCE_RETRY_LOG)
    rep = parse_pounce_report(DATA / "pounce_report_retry.json")
    s = _retries(log, rep)
    assert s["count"] == 1 and s["strategies"] == ["mu_strategy_fallback"] and s["promoted"] is False
    assert s["iterations_per_attempt"] == [5, 5] and s["source"] == "report"
    # without a report (e.g. a Pyomo change dropped --json-output), count from the log
    s = _retries(log, None)
    assert s["count"] == 1 and s["source"] == "log" and s["strategies"] == []


@pytest.mark.unit
def test_missing_report():
    assert parse_pounce_report(DATA / "does_not_exist.json") is None


@pytest.mark.unit
def test_ipopt_single_attempt_is_unchanged():
    log = parse_ipopt_log("This is Ipopt version 3.13.2, running with linear solver ma27.\n"
                          "Number of Iterations....: 7\nEXIT: Optimal Solution Found.\n")
    assert log.solver == "Ipopt" and log.iterations == 7 and log.iterations_per_attempt == [7]
    assert _retries(log, None)["count"] == 0


# ---------------------------------------------------------------- Uno
class _Enum:
    def __init__(self, value):
        self.value = value


@pytest.mark.unit
@pytest.mark.parametrize(
    "opt,sol,status",
    [
        ("SUCCESS", "FEASIBLE_KKT_POINT", "optimal"),
        ("SUCCESS", "FEASIBLE_SMALL_STEP", "acceptable"),
        ("SUCCESS", "INFEASIBLE_STATIONARY_POINT", "infeasible"),
        ("SUCCESS", "FEASIBLE_FJ_POINT", "solver_error"),
        ("ITERATION_LIMIT", "NOT_OPTIMAL", "max_iter"),
        ("TIME_LIMIT", "NOT_OPTIMAL", "time_limit"),
        ("EVALUATION_ERROR", "NOT_OPTIMAL", "solver_error"),
    ],
)
def test_uno_status_mapping(opt, sol, status):
    unopy = pytest.importorskip("unopy")
    from pse_nlp_benchmarker.solvers.uno import uno_status

    # Result carries enums; module constants are ints: both forms must map
    res = SimpleNamespace(optimization_status=_Enum(getattr(unopy, opt)), solution_status=_Enum(getattr(unopy, sol)))
    assert uno_status(res) == status
    res = SimpleNamespace(optimization_status=getattr(unopy, opt), solution_status=getattr(unopy, sol))
    assert uno_status(res) == status


@pytest.mark.unit
def test_uno_log(tmp_path):
    from pse_nlp_benchmarker.solvers.uno import parse_uno_log

    p = tmp_path / "solver.log"
    p.write_text("Running MUMPS v5.9.1\n\nUno 2.9.3 (LS Waechter-filter restoration primal-dual "
                 "interior-point method with exact Hessian)\nIterations:\t6\n")
    info = parse_uno_log(p)
    assert info["version"] == "2.9.3" and info["linear_solver"] == "MUMPS" and info["linear_solver_version"] == "5.9.1"
    assert info["method"].startswith("LS Waechter-filter")
    assert parse_uno_log(tmp_path / "missing.log") == {}
    # SQP presets report their QP solver first; it is not the linear solver
    p.write_text("Running BQPD v1.0\nRunning BQPD v1.0\nUno 2.9.3 (filterSQP)\n")
    info = parse_uno_log(p)
    assert info["subproblem_solvers"] == ["BQPD 1.0"] and "linear_solver" not in info
