"""Hooks for config prommis.uky (prommis.uky.uky_flowsheet)."""

from __future__ import annotations

import types


class _NoSolve:
    """Stand-in for the solver ``optimize_model`` builds: takes options, solves nothing."""

    def __init__(self):
        self.options = types.SimpleNamespace()

    def solve(self, *args, **kwargs):
        return None


def optimize_set_up(m):
    """The flowsheet's own ``optimize_model`` formulation, without its solve.

    ``optimize_model`` adds ``m.obj`` (0.01 x total leach/acid feed flow, plus 1e5 x
    (Al + Ca + Fe product flow - REE product flow)), the leach-feed H2SO4
    stoichiometry and HSO4 dissociation constraints and the HCl stoichiometry on acid
    feeds 2-3. It frees the leach liquid feed flow (lb 100 L/h) and acid
    concentrations (pH >= 0), the flows and concentrations of acid feeds 2-3, the
    rougher/cleaner organic recycle flows and the make-up DEHPA concentrations (dosage
    in [5, 20]), bounds the rougher scrub pH <= 6, and then solves with ipopt_v2.
    During the call its module-level ``get_solver`` returns a no-op solver and
    ``display_results`` is skipped, so only the formulation is built; the benchmark
    does the solve.
    """
    import prommis.uky.uky_flowsheet as fs_module

    saved = {k: getattr(fs_module, k) for k in ("get_solver", "check_optimal_termination", "display_results")}
    fs_module.get_solver = lambda *a, **k: _NoSolve()
    fs_module.check_optimal_termination = lambda results: True
    fs_module.display_results = lambda m: None
    try:
        fs_module.optimize_model(m)
    finally:
        for k, v in saved.items():
            setattr(fs_module, k, v)
