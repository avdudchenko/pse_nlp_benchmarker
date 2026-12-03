"""Capture and restore the state of a Pyomo/IDAES model.

Minimal adaptation of ``ModelState`` from multiperiod_ccro_analysis
(``utils/model_state_tool.py``, author A. V. Dudchenko) for benchmarking.

Each benchmark worker builds a fresh model and restores the initialized state
captured once per problem, so every solver starts from an identical point.
Compared with the original tool this version:

* also stores constraint ``scaling_factor`` suffix values (the original stored
  only the constraint-transform scaling), Objective active state, Block active
  state;
* stores only mutable Params (immutable ones can't be set);
* addresses components by name relative to the model, not by string replace;
* identifies structure by a SHA-256 hash of the sorted component names, and
  refuses to restore onto a model with a different structure unless asked;
* reports missing components as an error instead of a log warning;
* provides ``diff_states`` for the restore-vs-fresh-initialize validation gate.

Output recording (``add_expected_outputs`` etc.) is not carried over.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Any

from pyomo.environ import Block, Constraint, Objective, Param, Var
import idaes.core.util.scaling as iscale

SCHEMA_VERSION = 2  # 2: params stored as [value, parent name, index]


class StateMismatchError(RuntimeError):
    """Raised when a stored state does not match the target model."""


def _to_json_index(idx):
    """Component index -> JSON value (tuples become lists, recursively)."""
    if isinstance(idx, tuple):
        return [_to_json_index(i) for i in idx]
    return idx


def _from_json_index(idx):
    if isinstance(idx, list):
        return tuple(_from_json_index(i) for i in idx)
    return idx


def _name(comp, model) -> str:
    if comp is model:
        return ""
    return comp.getname(fully_qualified=True, relative_to=model)


def _json_default(obj):
    """numpy scalars (e.g. a value a flowsheet read from pandas) as plain Python numbers."""
    item = getattr(obj, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _structure_names(model) -> dict[str, list[str]]:
    return {
        "var": sorted(_name(v, model) for v in model.component_data_objects(Var)),
        "con": sorted(
            _name(c, model) for c in model.component_data_objects(Constraint)
        ),
        "obj": sorted(
            _name(o, model) for o in model.component_data_objects(Objective)
        ),
    }


def structure_hash(model) -> str:
    """SHA-256 over the sorted names of all Vars, Constraints and Objectives."""
    h = hashlib.sha256()
    for kind, names in _structure_names(model).items():
        h.update(kind.encode())
        for n in names:
            h.update(b"\0")
            h.update(n.encode())
    return h.hexdigest()


class ModelState:
    """A snapshot of a model's state that can be restored onto the same model
    or onto a freshly built model with the same structure.

    Usage::

        state = ModelState.capture(m, label="watertap.ro_erd")
        state.save("cache/watertap.ro_erd.json")
        ...
        m2 = build()
        ModelState.load("cache/watertap.ro_erd.json").restore(m2)
    """

    def __init__(self, data: dict[str, Any]):
        self.data = data

    # ------------------------------------------------------------------ capture
    @classmethod
    def capture(
        cls, model, label: str | None = None, metadata: dict | None = None
    ) -> "ModelState":
        vars_ = {}
        var_sf = {}
        for v in model.component_data_objects(Var):
            n = _name(v, model)
            vars_[n] = [v.value, v.lb, v.ub, v.fixed]
            sf = iscale.get_scaling_factor(v)
            if sf is not None:
                var_sf[n] = sf

        cons = {}
        con_sf = {}
        con_tf = {}
        for c in model.component_data_objects(Constraint):
            n = _name(c, model)
            cons[n] = c.active
            sf = iscale.get_scaling_factor(c)
            if sf is not None:
                con_sf[n] = sf
            tf = iscale.get_constraint_transform_applied_scaling_factor(c)
            if tf is not None:
                con_tf[n] = tf

        params = {}
        # Immutable Params are skipped: their values are inlined into the expressions,
        # and component_data_objects yields plain numbers for their entries.
        for parent in model.component_objects(Param):
            if not parent.mutable:
                continue
            for p in parent.values():
                # parent + index let restore() recreate entries of indexed Params that
                # Pyomo builds lazily on first access (e.g. during an initialize step)
                params[_name(p, model)] = [p.value, _name(parent, model), _to_json_index(p.index())]

        objs = {
            _name(o, model): o.active
            for o in model.component_data_objects(Objective)
        }
        blocks = {
            _name(b, model): b.active
            for b in model.component_data_objects(Block)
            if b is not model
        }

        data = {
            "schema_version": SCHEMA_VERSION,
            "label": label,
            "metadata": metadata or {},
            "structure_hash": structure_hash(model),
            "vars": vars_,
            "params": params,
            "constraints": cons,
            "objectives": objs,
            "blocks": blocks,
            "var_scaling": var_sf,
            "con_scaling": con_sf,
            "con_transform_scaling": con_tf,
        }
        return cls(data)

    # ------------------------------------------------------------------ restore
    def restore(self, model, check_structure: bool = True) -> None:
        """Restore this state onto ``model``.

        Args:
            model: target model; must have the same structure as the captured one
            check_structure: raise StateMismatchError when the structure hash
                differs. With False, every stored component must still exist on
                the target; extra components on the target are left untouched.
        """
        d = self.data
        if check_structure and structure_hash(model) != d["structure_hash"]:
            raise StateMismatchError(
                f"Model structure differs from stored state '{d.get('label')}'"
            )

        missing: list[str] = []

        # Resolve names through maps built from the target itself, using the same
        # naming as capture(). find_component() can't parse every index back from
        # its string form (e.g. "p[None]"), and is slow on large models.
        def lookup(ctype):
            return {_name(c, model): c for c in model.component_data_objects(ctype)}

        def apply(section, ctype, fn):
            comps = lookup(ctype)
            for n, val in d[section].items():
                c = comps.get(n)
                if c is None:
                    missing.append(n)
                else:
                    fn(c, val)

        # Deactivating a block does not change its children's own flags, so the
        # order of the activity sections doesn't matter.
        apply("blocks", Block, lambda b, active: b.activate() if active else b.deactivate())

        def set_var(v, rec):
            val, lb, ub, fixed = rec
            v.setlb(lb)
            v.setub(ub)
            v.set_value(val, skip_validation=True)
            v.fixed = fixed

        apply("vars", Var, set_var)

        # mutable Params only (immutable entries come back as plain numbers)
        params = {_name(p, model): p for parent in model.component_objects(Param) if parent.mutable
                  for p in parent.values()}
        param_parents = None
        for n, (val, parent_name, index) in d["params"].items():
            p = params.get(n)
            if p is not None:
                p.set_value(val)
                continue
            if param_parents is None:
                param_parents = {_name(c, model): c for c in model.component_objects(Param)}
            parent = param_parents.get(parent_name)
            if parent is not None and parent.mutable and parent.is_indexed():
                parent[_from_json_index(index)] = val  # creates the lazily built entry
            elif parent is not None and parent.mutable:
                # a scalar mutable Param declared with only default= has no data until
                # something sets it (e.g. unit initialization), so a model rebuilt with
                # setup steps only doesn't yield it from component_data_objects
                parent.set_value(val)
            else:
                missing.append(n)

        apply("constraints", Constraint, lambda c, active: c.activate() if active else c.deactivate())
        apply("objectives", Objective, lambda o, active: o.activate() if active else o.deactivate())

        # Scaling: the stored state is authoritative, so factors absent from it
        # are removed from the target.
        var_sf, con_sf, con_tf = d["var_scaling"], d["con_scaling"], d["con_transform_scaling"]
        for v in model.component_data_objects(Var):
            sf = var_sf.get(_name(v, model))
            if sf is None:
                iscale.unset_scaling_factor(v)
            else:
                iscale.set_scaling_factor(v, sf)
        for c in model.component_data_objects(Constraint):
            n = _name(c, model)
            sf = con_sf.get(n)
            if sf is None:
                iscale.unset_scaling_factor(c)
            else:
                iscale.set_scaling_factor(c, sf)
            tf = con_tf.get(n)
            if tf is None:
                iscale.constraint_scaling_transform_undo(c)
            else:
                iscale.constraint_scaling_transform(c, tf)

        if missing:
            raise StateMismatchError(
                f"{len(missing)} stored components not found on target model, "
                f"e.g. {missing[:5]}"
            )

    # ------------------------------------------------------------------ disk I/O
    def save(self, path: str | os.PathLike) -> None:
        os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
        tmp = f"{os.fspath(path)}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, default=_json_default)
        os.replace(tmp, path)  # atomic, so parallel workers never read a partial file

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ModelState":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("schema_version") != SCHEMA_VERSION:
            raise StateMismatchError(
                f"Unsupported state schema version {data.get('schema_version')}"
            )
        return cls(data)


# ---------------------------------------------------------------------- compare
def _close(a, b, rtol, atol) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    try:
        return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
    except TypeError:
        return a == b


def diff_states(
    a: ModelState, b: ModelState, rtol: float = 0.0, atol: float = 0.0, limit: int = 20
) -> dict[str, list]:
    """Compare two states. Returns ``{section: [differences...]}``; empty if equal.

    The default tolerance is zero (exact); restore-vs-fresh-initialize is expected
    to be bit-identical.
    """
    out: dict[str, list] = {}
    if a.data["structure_hash"] != b.data["structure_hash"]:
        out["structure_hash"] = [(a.data["structure_hash"], b.data["structure_hash"])]
    for section in (
        "vars", "params", "constraints", "objectives", "blocks",
        "var_scaling", "con_scaling", "con_transform_scaling",
    ):
        da, db = a.data[section], b.data[section]
        diffs = []
        for k in sorted(set(da) | set(db)):
            va, vb = da.get(k), db.get(k)
            if section == "params" and isinstance(va, list) and isinstance(vb, list):
                # [value, parent, index]: tolerance on the value, exact on the rest
                same = _close(va[0], vb[0], rtol, atol) and va[1:] == vb[1:]
            elif isinstance(va, list) and isinstance(vb, list):
                same = len(va) == len(vb) and all(
                    _close(x, y, rtol, atol) for x, y in zip(va, vb)
                )
            else:
                same = _close(va, vb, rtol, atol)
            if not same:
                diffs.append((k, va, vb))
                if len(diffs) >= limit:
                    break
        if diffs:
            out[section] = diffs
    return out
