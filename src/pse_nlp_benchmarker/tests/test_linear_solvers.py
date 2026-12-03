"""Component test: every linear solver the Ipopt configs use is in the shipped Ipopt
binary (idaes-ext) on this platform, and Ipopt really runs it (banner check)."""

import pytest
import pyomo.environ as pyo

from pse_nlp_benchmarker.runner import RunSettings, run_benchmark
from pse_nlp_benchmarker.solvers.ipopt_v2 import LINEAR_SOLVERS

pytestmark = [
    pytest.mark.component,
    pytest.mark.skipif(not pyo.SolverFactory("ipopt").available(exception_flag=False), reason="ipopt not available"),
]

CONFIGS = [f"ipopt_v2_{ls}{sfx}" for ls in LINEAR_SOLVERS for sfx in ("", "_presolve", "_wtscale")]


def test_linear_solver_configs_solve_the_toy(tmp_path):
    settings = RunSettings(problems=["test.toy"], solvers=["ipopt-watertap", *CONFIGS], steps=["base"],
                           time_limit_s=120, timeout_margin_s=120)
    res = run_benchmark(settings, tmp_path / "out", tmp_path / "cache", log=lambda *_: None)
    for c in res["cases"]:
        if c["solver"] in CONFIGS:
            assert c["verified_solved"], (c["case_id"], c["status"], c.get("error"))
            assert c["options_check"]["ok"], (c["case_id"], c["options_check"])
