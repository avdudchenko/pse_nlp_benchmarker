"""Solver-option sweeps: named option variants of a base solver config.

A sweep is a YAML file in this directory (``<id>.yaml``). It names its base configs and
a set of variants, each a set of solver options that override the base's. A variant of
base ``B`` with tag ``T`` has the solver id ``B+T`` (``ipopt_v2_presolve+bp_1e-8``).
The id resolves anywhere, including in a worker subprocess, because the YAML ships with
the package; a promoted variant is just its id listed under ``solvers:`` in
``benchmarks.yaml``.

File format::

    id: bound_push                 # must match the file name
    title: Bound push
    description: >-
      What the sweep tests.
    base: [ipopt_v2_presolve, pounce_v2_presolve]
    tracks: [square, optimize, cold]
    confirm_top: 3                 # variants per base taken from screen to confirm
    screen: [watertap.seawater_ro, ...]   # the screening set (Phase 0); empty: every problem
    variants:
      bp_1e-8:
        description: Bound push and fraction 1e-8.
        options: {bound_push: 1.0e-8, bound_frac: 1.0e-8}
      bp_1e-8+mu_1e-6:             # a tag may contain "+" after the first character
        extends: bp_1e-8           # start from another variant's options
        options: {mu_init: 1.0e-6}
      ws_recenter_none:
        only: [pounce_v2_presolve] # bases the variant applies to (default: all)
        options: {...}

Tags are unique across all sweeps, so a tag alone names a variant. Option values that
YAML reads as strings but are numbers (PyYAML reads ``1e-8`` as a string) are converted
to numbers, and booleans (a bare ``yes`` / ``no``) back to the words ``yes`` / ``no``.

Stages (``pse-bench sweep``): **screen** runs every variant on the screening set
(Linux); **confirm** runs the best ``confirm_top`` variants per base on every problem
and OS; a variant that passes the promotion rule (``analysis.passes_rule``) on every
OS is promoted by a reviewed pull request that adds its id to ``benchmarks.yaml``.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from importlib import resources

STAGES = ("screen", "confirm")
_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+\-]*$")
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


class SweepError(ValueError):
    """A sweep file is invalid, or a variant id doesn't resolve."""


@dataclass(frozen=True)
class Variant:
    tag: str
    sweep: str
    options: dict
    description: str = ""
    only: tuple | None = None  # bases it applies to (None: every base of the sweep)

    def applies_to(self, base: str) -> bool:
        return self.only is None or base in self.only


@dataclass(frozen=True)
class Sweep:
    id: str
    title: str
    description: str
    base: tuple
    tracks: tuple
    screen: tuple
    confirm_top: int
    variants: dict = field(default_factory=dict)  # tag -> Variant, in file order

    def variant_ids(self, tags=None, bases=None) -> list[str]:
        """Solver ids ``base+tag`` for the given tags (default: all) and bases (default: the
        sweep's), base by base, skipping variants that don't apply to a base."""
        tags = list(self.variants) if tags is None else list(tags)
        unknown = [t for t in tags if t not in self.variants]
        if unknown:
            raise SweepError(f"sweep {self.id}: unknown variant(s) {unknown}; known: {list(self.variants)}")
        out = []
        for b in (self.base if bases is None else bases):
            out += [f"{b}+{t}" for t in tags if self.variants[t].applies_to(b)]
        return out


def _coerce(v):
    if isinstance(v, bool):  # YAML reads a bare yes / no as a boolean; the solvers want the word
        return "yes" if v else "no"
    if isinstance(v, str) and _NUMBER.match(v.strip()):
        f = float(v)
        return int(f) if re.fullmatch(r"[-+]?\d+", v.strip()) else f
    return v


def _parse(data: dict, name: str) -> Sweep:
    def need(key, kind):
        if not isinstance(data.get(key), kind):
            raise SweepError(f"{name}: '{key}' must be a {kind.__name__}")
        return data[key]

    sid = need("id", str)
    if sid != name:
        raise SweepError(f"{name}.yaml: id {sid!r} must match the file name")
    base = tuple(need("base", list))
    raw = need("variants", dict)
    variants: dict[str, Variant] = {}
    for tag, spec in raw.items():
        tag = str(tag)
        if not _TAG.match(tag):
            raise SweepError(f"{name}: variant tag {tag!r} may only use letters, digits and _ . + -")
        spec = spec or {}
        unknown = set(spec) - {"description", "options", "extends", "only"}
        if unknown:
            raise SweepError(f"{name}/{tag}: unknown keys {sorted(unknown)}")
        opts = {}
        if spec.get("extends"):
            parent = variants.get(str(spec["extends"]))
            if parent is None:
                raise SweepError(f"{name}/{tag}: extends {spec['extends']!r}, which must be defined earlier in the file")
            opts.update(parent.options)
        opts.update({str(k): _coerce(v) for k, v in (spec.get("options") or {}).items()})
        if not opts:
            raise SweepError(f"{name}/{tag}: no options")
        only = spec.get("only")
        if only is not None:
            only = tuple(only)
            bad = [b for b in only if b not in base]
            if bad:
                raise SweepError(f"{name}/{tag}: only {bad} are not bases of the sweep")
        variants[tag] = Variant(tag=tag, sweep=sid, options=opts, description=str(spec.get("description", "")), only=only)
    if not variants:
        raise SweepError(f"{name}: no variants")
    return Sweep(
        id=sid,
        title=str(data.get("title", sid)),
        description=str(data.get("description", "")).strip(),
        base=base,
        tracks=tuple(data.get("tracks") or ("square", "optimize", "cold")),
        screen=tuple(data.get("screen") or ()),
        confirm_top=int(data.get("confirm_top", 3)),
        variants=variants,
    )


@functools.lru_cache(maxsize=None)
def load_sweeps() -> dict[str, Sweep]:
    """Every sweep shipped with the package, by id. Tags must be unique across sweeps."""
    import yaml

    out: dict[str, Sweep] = {}
    seen: dict[str, str] = {}
    root = resources.files("pse_nlp_benchmarker") / "sweeps"
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".yaml"):
            continue
        name = entry.name[: -len(".yaml")]
        sweep = _parse(yaml.safe_load(entry.read_text(encoding="utf-8")) or {}, name)
        for tag in sweep.variants:
            if tag in seen:
                raise SweepError(f"variant tag {tag!r} is defined in both {seen[tag]} and {sweep.id}")
            seen[tag] = sweep.id
        out[sweep.id] = sweep
    return out


def get_sweep(sweep_id: str) -> Sweep:
    sweeps = load_sweeps()
    if sweep_id not in sweeps:
        raise SweepError(f"unknown sweep {sweep_id!r}; known: {', '.join(sweeps)}")
    return sweeps[sweep_id]


def split_id(solver_id: str) -> tuple[str, str | None]:
    """``"ipopt_v2_presolve+bp_1e-8"`` -> ``("ipopt_v2_presolve", "bp_1e-8")``; a plain
    id -> ``(id, None)``. Only the first ``+`` splits: tags may contain ``+``."""
    if "+" not in solver_id:
        return solver_id, None
    base, tag = solver_id.split("+", 1)
    return base, tag


def is_variant(solver_id: str) -> bool:
    return "+" in solver_id


def find_variant(solver_id: str) -> Variant:
    """The variant a ``base+tag`` id names. Raises SweepError if the tag is unknown or
    doesn't apply to the base."""
    base, tag = split_id(solver_id)
    if tag is None:
        raise SweepError(f"{solver_id!r} is not a variant id (base+tag)")
    for sweep in load_sweeps().values():
        if tag in sweep.variants:
            v = sweep.variants[tag]
            if base not in sweep.base or not v.applies_to(base):
                raise SweepError(f"variant {tag!r} (sweep {sweep.id}) does not apply to base {base!r}")
            return v
    raise SweepError(f"unknown variant tag {tag!r} in {solver_id!r}")


def variant_overrides(solver_id: str) -> dict | None:
    """The option overrides of a variant id, or None for a plain id."""
    return dict(find_variant(solver_id).options) if is_variant(solver_id) else None


def variant_record(solver_id: str) -> dict | None:
    """The ``variant`` field of a case result: what the variant is and changes."""
    if not is_variant(solver_id):
        return None
    base, tag = split_id(solver_id)
    v = find_variant(solver_id)
    return {"of": base, "tag": tag, "sweep": v.sweep, "overrides": dict(v.options), "description": v.description}
