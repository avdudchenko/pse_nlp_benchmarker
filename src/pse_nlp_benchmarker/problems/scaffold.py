"""``pse-bench config scaffold``: write a starting problem config for a flowsheet module.

1. Finds the module's entry points by their conventional names:
   ``build``, ``set_operating_conditions``, ``initialize_system`` / ``initialize``,
   ``add_costing``, ``initialize_costing``.
2. With ``run=True``, builds and initializes the flowsheet, then records under
   ``notes`` (ignored by the loader):

   - fixed variables outside property/reaction parameter blocks, as candidate
     decision variables, with their values and units
   - existing objectives
   - costing blocks and LCOW-like components
   - degrees of freedom

The output is a starting point to edit by hand, then check with ``config check``.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
from pathlib import Path

# (function name, kind), in the usual order of a flowsheet's main()
_CANDIDATE_STEPS = [
    ("set_operating_conditions", "setup"),
    ("initialize_system", "initialize"),
    ("initialize", "initialize"),
    ("add_costing", "setup"),
    ("initialize_costing", "initialize"),
]
_METRIC = re.compile(r"(LCOW|LCOT|levelized|specific_energy|SEC\b)", re.I)
MAX_CANDIDATES = 200


def _takes_model_only(fn) -> bool:
    try:
        params = [p for p in inspect.signature(fn).parameters.values()]
    except (TypeError, ValueError):
        return False
    required = [p for p in params if p.default is inspect.Parameter.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(required) == 1


def scaffold(module: str, problem_id: str, package: str | None = None, run: bool = False) -> dict:
    mod = importlib.import_module(module)
    if not hasattr(mod, "build"):
        raise SystemExit(f"{module} has no build() function; write the entry section by hand")
    steps = []
    seen_init = False
    for name, kind in _CANDIDATE_STEPS:
        fn = getattr(mod, name, None)
        if fn is None or not callable(fn) or not _takes_model_only(fn):
            continue
        if kind == "initialize" and name == "initialize" and seen_init:
            continue
        seen_init |= kind == "initialize"
        steps.append({"function": name, "kind": kind})
    cfg = {
        "$schema": "../schema.json",
        "id": problem_id,
        "schema_version": 1,
        "package": package or problem_id.split(".", 1)[0],
        "description": (mod.__doc__ or "").strip().splitlines()[0] if mod.__doc__ else "",
        "tags": [],
        "notes": {"scaffold": f"generated from {module}; edit, then run `pse-bench config check {problem_id}`"},
        "entry": {"module": module, "build": {"function": "build", "kwargs": {}}, "steps": steps},
        "square": {},
        "key_outputs": {},
    }
    if run:
        cfg["notes"].update(_inspect(cfg))
    return cfg


def _in_parameter_block(comp) -> bool:
    try:
        from idaes.core import PhysicalParameterBlock, ReactionParameterBlock
    except ImportError:  # pragma: no cover
        return False
    b = comp.parent_block()
    while b is not None:
        if isinstance(b, (PhysicalParameterBlock, ReactionParameterBlock)):
            return True
        b = b.parent_block()
    return False


def _inspect(cfg_dict: dict) -> dict:
    import pyomo.environ as pyo

    from .apply import degrees_of_freedom
    from .config import build_model, parse_problem

    cfg = parse_problem({k: v for k, v in cfg_dict.items() if k != "$schema"})
    m, timings = build_model(cfg)
    fixed = []
    for v in m.component_data_objects(pyo.Var, descend_into=True):
        if not v.fixed or _in_parameter_block(v):
            continue
        units = pyo.units.get_units(v)
        fixed.append({"var": v.name, "value": v.value, "units": str(units) if units is not None else None})
        if len(fixed) >= MAX_CANDIDATES:
            break
    metrics = sorted(
        c.name
        for c in m.component_data_objects((pyo.Var, pyo.Expression), descend_into=True)
        if _METRIC.search(c.local_name)
    )
    return {
        "degrees_of_freedom_after_steps": degrees_of_freedom(m),
        "step_timings_s": timings,
        "existing_objectives": [o.name for o in m.component_data_objects(pyo.Objective, descend_into=True)],
        "costing_blocks": sorted({b.name for b in m.component_data_objects(pyo.Block, descend_into=True) if b.local_name == "costing"})[:50],
        "candidate_metrics": metrics[:50],
        "candidate_decision_variables": fixed,
        "candidate_decision_variables_truncated": len(fixed) >= MAX_CANDIDATES,
    }


def write_scaffold(cfg: dict, out: str | Path) -> Path:
    out = Path(out)
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, default=str) + "\n", encoding="utf-8")
    return out
