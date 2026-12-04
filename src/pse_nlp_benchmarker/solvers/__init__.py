"""Solver registry: config id -> adapter."""

from __future__ import annotations

from .base import SolveOutcome, SolverAdapter
from .idaes import IpoptIDAES
from .ipopt_v2 import ADAPTERS as _V2
from .pounce import ADAPTERS as _POUNCE
from .testing import ADAPTERS as _TEST
from .uno import ADAPTERS as _UNO
from .watertap import IpoptWaterTAP

_REGISTRY: dict[str, SolverAdapter] = {a.id: a for a in [IpoptWaterTAP(), IpoptIDAES(), *_V2, *_POUNCE, *_UNO, *_TEST]}


def get_adapter(solver_id: str) -> SolverAdapter:
    try:
        return _REGISTRY[solver_id]
    except KeyError:
        raise KeyError(f"Unknown solver {solver_id!r}; known: {', '.join(list_solvers())}") from None


def list_solvers(include_test: bool = False) -> list[str]:
    return [k for k in _REGISTRY if include_test or not k.startswith("_test")]


__all__ = ["SolveOutcome", "SolverAdapter", "get_adapter", "list_solvers"]
