"""Solver registry: config id -> adapter.

Option variants (``base+tag``, defined in ``pse_nlp_benchmarker/sweeps/*.yaml``) are
built on first use from their base config's adapter.
"""

from __future__ import annotations

from .base import SolveOutcome, SolverAdapter
from .idaes import IpoptIDAES
from .ipopt_v2 import ADAPTERS as _V2
from .pounce import ADAPTERS as _POUNCE
from .testing import ADAPTERS as _TEST
from .uno import ADAPTERS as _UNO
from .watertap import IpoptWaterTAP

_REGISTRY: dict[str, SolverAdapter] = {a.id: a for a in [IpoptWaterTAP(), IpoptIDAES(), *_V2, *_POUNCE, *_UNO, *_TEST]}
_VARIANTS: dict[str, SolverAdapter] = {}


def _variant_adapter(solver_id: str) -> SolverAdapter:
    from pse_nlp_benchmarker.sweeps import SweepError, find_variant, split_id, variant_record

    base_id, _ = split_id(solver_id)
    if base_id not in _REGISTRY:
        raise KeyError(f"Unknown base solver {base_id!r} in variant {solver_id!r}")
    try:
        v = find_variant(solver_id)
    except SweepError as err:
        raise KeyError(str(err)) from None
    base = _REGISTRY[base_id]
    opts = ", ".join(f"{k}={val}" for k, val in v.options.items())
    adapter = base.with_options(solver_id, v.options, f"{base.description}; options: {opts}")
    adapter.variant = variant_record(solver_id)
    return adapter


def get_adapter(solver_id: str) -> SolverAdapter:
    if solver_id in _REGISTRY:
        return _REGISTRY[solver_id]
    if "+" in solver_id:
        if solver_id not in _VARIANTS:
            _VARIANTS[solver_id] = _variant_adapter(solver_id)
        return _VARIANTS[solver_id]
    raise KeyError(f"Unknown solver {solver_id!r}; known: {', '.join(list_solvers())}")


def list_solvers(include_test: bool = False) -> list[str]:
    return [k for k in _REGISTRY if include_test or not k.startswith("_test")]


__all__ = ["SolveOutcome", "SolverAdapter", "get_adapter", "list_solvers"]
