import pytest

from pse_nlp_benchmarker.solvers.ipopt_log import exit_status, parse_ipopt_log

LOG_313 = """
List of user-set options:

                                    Name   Value                used
              acceptable_constr_viol_tol = 1e-08                 yes
                      bound_relax_factor = 0                     yes
                          linear_solver = ma27                  yes
                                max_iter = 3000                  yes
                      nlp_scaling_method = gradient-based        yes
                             output_file = C:\\tmp\\run\\solver.log  yes
                                     tol = 1e-08                 yes

******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
******************************************************************************

This is Ipopt version 3.13.2, running with linear solver ma27.

iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls
   0  0.0000000e+00 1.53e+00 0.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0
   1  0.0000000e+00 2.41e-02 0.00e+00  -1.0 6.11e-01    -  1.00e+00 1.00e+00h  1
   2  0.0000000e+00 6.57e-08 0.00e+00  -3.8 9.60e-03    -  1.00e+00 1.00e+00h  1

Number of Iterations....: 2

Total CPU secs in IPOPT (w/o function evaluations)   =      0.012
Total CPU secs in NLP function evaluations           =      0.003

EXIT: Optimal Solution Found.
"""

LOG_314 = """
This is Ipopt version 3.14.17, running with linear solver MUMPS 5.7.3.

Number of Iterations....: 41

Total seconds in IPOPT                               = 1.250

EXIT: Converged to a point of local infeasibility. Problem may be infeasible.
"""

LOG_ABORTED = """
This is Ipopt version 3.13.2, running with linear solver ma27.

iter    objective    inf_pr   inf_du lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls
   0  0.0000000e+00 1.53e+00 0.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0
   1  0.0000000e+00 2.41e-02 0.00e+00  -1.0 6.11e-01    -  1.00e+00 1.00e+00h  1
   2r 0.0000000e+00 2.41e-02 9.99e+02   0.4 0.00e+00    -  0.00e+00 0.00e+00R  1
"""


@pytest.mark.unit
def test_parse_313_log():
    log = parse_ipopt_log(LOG_313)
    assert log.version == "3.13.2" and log.linear_solver == "ma27"
    assert log.iterations == 2
    assert log.status == "optimal" and log.exit_message == "Optimal Solution Found."
    assert log.time_ipopt_s == pytest.approx(0.012) and log.solver_time_s == pytest.approx(0.015)
    assert log.user_options["tol"] == 1e-8
    assert log.user_options["max_iter"] == 3000 and isinstance(log.user_options["max_iter"], int)
    assert log.user_options["bound_relax_factor"] == 0
    assert log.user_options["nlp_scaling_method"] == "gradient-based"
    assert log.user_options["output_file"] == "C:\\tmp\\run\\solver.log"


@pytest.mark.unit
def test_parse_314_log():
    log = parse_ipopt_log(LOG_314)
    assert log.version == "3.14.17" and log.linear_solver == "MUMPS"
    assert log.iterations == 41
    assert log.status == "infeasible"
    assert log.solver_time_s == pytest.approx(1.25)


@pytest.mark.unit
def test_aborted_log_falls_back_to_last_iteration_row():
    log = parse_ipopt_log(LOG_ABORTED)
    assert log.iterations == 2  # includes the restoration-phase row "2r"
    assert log.status is None and log.exit_message is None


@pytest.mark.unit
@pytest.mark.parametrize(
    "msg,status",
    [
        ("Optimal Solution Found.", "optimal"),
        ("Solved To Acceptable Level.", "acceptable"),
        ("Maximum Number of Iterations Exceeded.", "max_iter"),
        ("Maximum CPU time exceeded.", "time_limit"),
        ("Maximum wallclock time exceeded.", "time_limit"),
        ("Restoration Failed!", "restoration_failed"),
        ("Invalid number in NLP function or derivative detected.", "solver_error"),
        (None, None),
    ],
)
def test_exit_status(msg, status):
    assert exit_status(msg) == status


@pytest.mark.unit
def test_empty_log():
    log = parse_ipopt_log("")
    assert not log.found and log.iterations is None and log.status is None
