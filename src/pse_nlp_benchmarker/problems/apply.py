"""Apply a problem config's ``square`` / ``optimize`` / ``step`` sections to a model.

Order of operations within a section:

    hooks -> deactivate -> activate -> unfix -> fix -> swap -> constraints -> objective

Config Params live on a ``benchmark`` block attached to the model, which is created
by :func:`ensure_benchmark_block` before any section is applied. Constraints and the
objective are added to that block. Adding an objective deactivates every other
active objective first.

How each case is assembled (see :func:`prepare_case` in the worker):

====================  =========================================================
square / base         setup steps -> restore *initialized* -> square section
square / <size>       setup steps -> square section -> restore *solved*
                      -> step.square.apply -> target value
optimize / base       setup steps -> square section -> restore *solved*
                      -> optimize section
optimize / <size>     ... optimize section -> step.optimize.apply -> target value
cold / base           setup steps -> restore *initialized* -> square section
                      -> free variables reset to their setup-step values
====================  =========================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pyomo.environ as pyo

from .config import ConfigError, ProblemConfig, parse_call
from .expr import convert_value, parse_expression, parse_units

BENCHMARK_BLOCK = "benchmark"


class CaseSetupError(RuntimeError):
    """A config could not be applied, or produced an invalid problem (config_failed)."""


class Resolver:
    """Resolve config references to model components.

    Dotted names go through ``find_component``. Names it can't parse (e.g. indices
    containing ``None``) fall back to a lookup map built from the model's own
    component names. Names without a dot or index are config Params.
    """

    def __init__(self, model):
        self.model = model
        self._map = None

    def component(self, name: str):
        name = name.strip()
        if "." not in name and "[" not in name:
            blk = getattr(self.model, BENCHMARK_BLOCK, None)
            p = getattr(blk, name, None) if blk is not None else None
            if p is None:
                raise CaseSetupError(f"unknown config param {{{name}}}")
            return p
        c = self.model.find_component(name)
        if c is None:
            if self._map is None:
                # hasattr: entries of immutable indexed Params come back as plain numbers
                self._map = {
                    d.name: d
                    for d in self.model.component_data_objects(
                        (pyo.Var, pyo.Param, pyo.Expression, pyo.Constraint, pyo.Objective, pyo.Block),
                        descend_into=True,
                    )
                    if hasattr(d, "name")
                }
            c = self._map.get(name)
        if c is None:
            raise CaseSetupError(f"component {name!r} not found on the model")
        return c

    def var(self, name: str):
        c = self.component(name)
        if not isinstance(c, pyo.Var) and not getattr(c, "is_variable_type", lambda: False)():
            raise CaseSetupError(f"{name!r} is not a variable")
        if c.is_indexed():
            raise CaseSetupError(f"{name!r} is an indexed variable; give a single index")
        return c


def ensure_benchmark_block(m, cfg: ProblemConfig):
    """Create the ``benchmark`` block with the config Params (idempotent)."""
    blk = getattr(m, BENCHMARK_BLOCK, None)
    if blk is not None:
        return blk
    blk = pyo.Block()
    m.add_component(BENCHMARK_BLOCK, blk)
    for name, spec in cfg.params.items():
        units = parse_units(spec["units"]) if spec.get("units") else pyo.units.dimensionless
        blk.add_component(name, pyo.Param(initialize=float(spec["value"]), mutable=True, units=units))
    return blk


@dataclass
class SectionInfo:
    decision_vars: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    objective: str | None = None


def apply_section(m, cfg: ProblemConfig, section: dict, where: str) -> SectionInfo:
    """Apply one config section to ``m``. Raises CaseSetupError on any problem."""
    info = SectionInfo()
    if not section:
        return info
    blk = ensure_benchmark_block(m, cfg)
    r = Resolver(m)
    try:
        for i, h in enumerate(section.get("hooks", [])):
            call = parse_call(h, f"{where}.hooks[{i}]")
            cfg.resolve(call.function)(m, **call.kwargs)
        for name in section.get("deactivate", []):
            r.component(name).deactivate()
        for name in section.get("activate", []):
            r.component(name).activate()
        for spec in section.get("unfix", []):
            v = r.var(spec["var"])
            v.unfix()
            units = spec.get("units")
            if "lb" in spec:
                v.setlb(None if spec["lb"] is None else convert_value(spec["lb"], units, v))
            if "ub" in spec:
                v.setub(None if spec["ub"] is None else convert_value(spec["ub"], units, v))
            info.decision_vars.append(v.name)
        for spec in section.get("fix", []):
            v = r.var(spec["var"])
            if "value" in spec:
                v.fix(convert_value(spec["value"], spec.get("units"), v))
            else:
                v.fix()
        for spec in section.get("swap", []):
            r.var(spec["unfix"]).unfix()
            r.var(spec["fix"]).fix()
        for name, text in section.get("constraints", {}).items():
            if blk.component(name) is not None:
                raise CaseSetupError(f"{where}: constraint name {name!r} already used")
            blk.add_component(name, pyo.Constraint(expr=parse_expression(text, r.component, kind="relational")))
            info.constraints.append(f"{BENCHMARK_BLOCK}.{name}")
        if "objective" in section:
            for o in m.component_data_objects(pyo.Objective, active=True, descend_into=True):
                o.deactivate()
            spec = section["objective"]
            sense = pyo.maximize if spec.get("sense") == "maximize" else pyo.minimize
            blk.add_component("objective", pyo.Objective(expr=parse_expression(spec["expr"], r.component, kind="numeric"), sense=sense))
            info.objective = f"{BENCHMARK_BLOCK}.objective"
    except (CaseSetupError, ConfigError):
        raise
    except Exception as err:
        raise CaseSetupError(f"{where}: {err!r}") from err
    return info


def degrees_of_freedom(m) -> int:
    from idaes.core.util.model_statistics import degrees_of_freedom as dof

    return int(dof(m))


def active_objectives(m) -> list:
    return list(m.component_data_objects(pyo.Objective, active=True, descend_into=True))


def check_square(m) -> int:
    dof = degrees_of_freedom(m)
    if dof != 0:
        raise CaseSetupError(f"square problem has {dof} degrees of freedom (must be 0)")
    return dof


def check_optimize(m, info: SectionInfo) -> int:
    dof = degrees_of_freedom(m)
    if dof <= 0:
        raise CaseSetupError(f"optimization problem has {dof} degrees of freedom (must be > 0)")
    if len(active_objectives(m)) != 1:
        raise CaseSetupError(f"optimization problem has {len(active_objectives(m))} active objectives (must be 1)")
    r = Resolver(m)
    unbounded = [n for n in info.decision_vars if r.var(n).lb is None or r.var(n).ub is None]
    if unbounded:
        raise CaseSetupError(f"decision variables need both bounds: {unbounded}")
    return dof


def apply_step(m, cfg: ProblemConfig, track: str, size: str, run_apply: bool | None = None) -> dict:
    """Apply ``step.<track>`` with the value for ``size``. Returns step info for the result.

    The step's ``apply`` section (e.g. a swap) runs when actually stepping
    (``size != "base"``). For ``size == "base"`` it only runs when ``run_apply`` is
    True, which is how continuation sets up its base point. A base case itself stays
    the plain square/optimize problem, and only records the target's base value.
    """
    sdef = cfg.step.get(track)
    if sdef is None:
        raise CaseSetupError(f"no step definition for track {track!r}")
    if run_apply is None:
        run_apply = size != "base"
    if run_apply and "apply" in sdef:
        apply_section(m, cfg, sdef["apply"], f"step.{track}.apply")
    r = Resolver(m)
    target = sdef["target"]
    if "var" in target:
        comp = r.var(target["var"])
        if run_apply and not comp.fixed:
            raise CaseSetupError(f"step target {target['var']!r} is not fixed (add a swap in step.{track}.apply)")
        name = comp.name
    else:
        comp = r.component(target["param"])
        name = f"{BENCHMARK_BLOCK}.{target['param']}"
    current = pyo.value(comp)
    values = sdef["values"]
    info = {"target": name, "size": size, "value": None, "base_value": current, "base_expected": values.get("base"), "base_mismatch": False}
    if values.get("base") is not None:
        expected = convert_value(values["base"], sdef.get("units"), comp)
        info["base_mismatch"] = not math.isclose(current, expected, rel_tol=1e-3, abs_tol=1e-12)
    if size == "base":
        return info
    new = convert_value(values[size], sdef.get("units"), comp)
    set_target(comp, new)
    info["value"] = new
    return info


def set_target(comp, value: float) -> None:
    """Set a step target: fix a variable at ``value``, or set a config Param."""
    if isinstance(comp, pyo.Var) or getattr(comp, "is_variable_type", lambda: False)():
        comp.fix(value)
    else:
        comp.set_value(value)


def step_target(m, cfg: ProblemConfig, track: str, size: str):
    """The step target component and its (base, final) values for a continuation.

    The model must already be at the base point, with ``apply_step(..., "base")``
    applied: that runs the step's ``apply`` section (e.g. a swap) and leaves the
    target at its base value.
    """
    sdef = cfg.step[track]
    r = Resolver(m)
    target = sdef["target"]
    comp = r.var(target["var"]) if "var" in target else r.component(target["param"])
    return comp, float(pyo.value(comp)), convert_value(sdef["values"][size], sdef.get("units"), comp)


def key_outputs(m, cfg: ProblemConfig) -> dict:
    """Evaluate the config's key outputs at the current point (None if not evaluable)."""
    r = Resolver(m)
    out = {}
    for name, text in cfg.key_outputs.items():
        try:
            out[name] = float(pyo.value(parse_expression(text, r.component, kind="numeric")))
        except Exception:
            out[name] = None
    return out
