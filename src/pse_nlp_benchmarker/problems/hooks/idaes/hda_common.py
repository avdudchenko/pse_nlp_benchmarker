"""Shared helpers for the HDA costing-notebook configs (idaes.hda_flash, idaes.hda_distillation).

``hda_flowsheets_for_costing_notebook.hda_with_flash()`` and ``hda_with_distillation()``
each build, set inputs, (scale,) initialize and solve in one call. ``build_until_initialization``
runs the upstream function unchanged up to the point where it starts its sequential-
decomposition initialization: the flowsheet is built, its inputs are set, its scaling
factors are set, and the ``SequentialDecomposition`` object is configured with the
upstream tear guesses. There the call is stopped (``seq.run`` raises instead of running),
and the configured decomposition and the upstream unit-initialization function are kept
so that ``run_deferred_initialization`` can run them later, as an ``initialize`` step.
The build therefore stays cheap in the workers, which replay only the setup steps.
"""

from __future__ import annotations

_MODULE = "idaes_examples.notebooks.docs.flowsheets.hda_flowsheets_for_costing_notebook"

# id(model) -> (SequentialDecomposition, unit function); filled by the build, consumed
# by the initialize step in the same process.
_DEFERRED: dict[int, tuple] = {}


class _StopAtInitialization(Exception):
    pass


def _module():
    import importlib

    return importlib.import_module(_MODULE)


def build_until_initialization(function_name: str):
    """Run ``<module>.<function_name>(tee=False)`` up to its ``seq.run(m, function)``."""
    from pyomo.network import SequentialDecomposition

    fs_module = _module()

    class _DeferredSD(SequentialDecomposition):
        def run(self, model, function):
            raise _StopAtInitialization(model, self, function)

    saved = fs_module.SequentialDecomposition
    fs_module.SequentialDecomposition = _DeferredSD
    try:
        getattr(fs_module, function_name)(tee=False)
    except _StopAtInitialization as stop:
        m, seq, function = stop.args
    else:  # pragma: no cover - upstream changed
        raise RuntimeError(f"{_MODULE}.{function_name} no longer initializes with SequentialDecomposition.run")
    finally:
        fs_module.SequentialDecomposition = saved
    _DEFERRED[id(m)] = (seq, function)
    return m


def run_deferred_initialization(m):
    """The upstream ``seq.run(m, function)``: Wegstein tear, 3 iterations, unit initializers."""
    from pyomo.network import SequentialDecomposition

    seq, function = _DEFERRED.pop(id(m))
    SequentialDecomposition.run(seq, m, function)


def solve_ground_truth(m):
    """Upstream's full-flowsheet solve with IDAES ``get_solver()`` (no arguments)."""
    from idaes.core.solvers import get_solver
    from pyomo.environ import TerminationCondition

    results = get_solver().solve(m)
    if results.solver.termination_condition != TerminationCondition.optimal:
        raise RuntimeError(f"get_solver() did not solve the flowsheet: {results.solver.termination_condition}")
