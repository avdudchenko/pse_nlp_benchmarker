"""Restricted expression language for problem configs.

Constraints, objectives and key outputs are written as strings with component
references in braces::

    "{fs.gac.conc_ratio_avg} <= {conc_target}"
    "{fs.costing.LCOW}"
    "0.5 * {fs.P1.work_mechanical[0.0]} / {fs.feed.flow_vol[0.0]}"

``{dotted.name[index]}`` resolves to a model component, and ``{name}`` (no dot)
resolves to a config Param. Only the following are allowed:

* numbers and references
* the operators ``+ - * / **`` and unary minus/plus
* the comparisons ``<= >= == < >``, plus a ranged ``a <= x <= b``
* the functions ``log``, ``log10``, ``exp`` and ``sqrt``

The string is parsed with :mod:`ast` and walked node by node; there is no ``eval``,
so a config can only express math, never run code. Anything more complex goes in a
Python hook.

Units strings such as ``"mg/L"`` or ``"kg/m**3"`` use the same parser, with names
resolved as Pyomo units.
"""

from __future__ import annotations

import ast
import operator
import re
from typing import Callable

import pyomo.environ as pyo

from .config import ConfigError

_REF = re.compile(r"\{([^{}]+)\}")
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_CMP = {ast.LtE: "<=", ast.Lt: "<", ast.GtE: ">=", ast.Gt: ">", ast.Eq: "=="}
_FUNCS = {"log": pyo.log, "log10": pyo.log10, "exp": pyo.exp, "sqrt": pyo.sqrt}


def references(text: str) -> list[str]:
    """The ``{...}`` references in an expression string, in order."""
    return [r.strip() for r in _REF.findall(text)]


def _substitute(text: str) -> tuple[str, dict[str, str]]:
    refs: dict[str, str] = {}

    def repl(mt):
        key = f"__ref{len(refs)}"
        refs[key] = mt.group(1).strip()
        return f" {key} "

    return _REF.sub(repl, text), refs


def _relational(op, a, b):
    if op in ("<=", "<"):
        return a <= b
    if op in (">=", ">"):
        return a >= b
    return a == b


class _Walker:
    def __init__(self, text: str, resolve: Callable[[str], object], allow_names: bool = False):
        self.text = text
        self.resolve = resolve
        self.allow_names = allow_names
        src, self.refs = _substitute(text)
        try:
            self.tree = ast.parse(src.strip(), mode="eval")
        except SyntaxError as err:
            raise ConfigError(f"Cannot parse expression {text!r}: {err.msg}") from None

    def fail(self, node, what):
        raise ConfigError(f"Not allowed in expression {self.text!r}: {what}")

    def visit(self, node):
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                self.fail(node, f"constant {node.value!r}")
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.refs:
                return self.resolve(self.refs[node.id])
            if self.allow_names:
                return self.resolve(node.id)
            self.fail(node, f"bare name {node.id!r} (wrap component references in braces)")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](self.visit(node.left), self.visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](self.visit(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
                self.fail(node, "function call (only log, log10, exp, sqrt)")
            if len(node.args) != 1 or node.keywords:
                self.fail(node, f"{node.func.id}() takes exactly one positional argument")
            return _FUNCS[node.func.id](self.visit(node.args[0]))
        if isinstance(node, ast.Compare):
            ops = [_CMP.get(type(o)) for o in node.ops]
            if None in ops:
                self.fail(node, "comparison operator")
            vals = [self.visit(node.left)] + [self.visit(c) for c in node.comparators]
            if len(ops) == 1:
                return _relational(ops[0], vals[0], vals[1])
            if len(ops) == 2 and ops[0] in ("<=", "<") and ops[1] in ("<=", "<"):
                return pyo.inequality(vals[0], vals[1], vals[2])
            if len(ops) == 2 and ops[0] in (">=", ">") and ops[1] in (">=", ">"):
                return pyo.inequality(vals[2], vals[1], vals[0])
            self.fail(node, "chained comparison (only a <= x <= b or a >= x >= b)")
        self.fail(node, type(node).__name__)


def _is_relational(tree) -> bool:
    return isinstance(tree.body, ast.Compare)


def parse_expression(text: str, resolve: Callable[[str], object], kind: str = "any"):
    """Build a Pyomo expression from ``text``.

    Args:
        text: expression string with ``{...}`` references
        resolve: maps a reference (text inside the braces) to a Pyomo component
        kind: "relational" (constraints), "numeric" (objectives, key outputs), or "any"
    """
    w = _Walker(text, resolve)
    if kind == "relational" and not _is_relational(w.tree):
        raise ConfigError(f"Constraint {text!r} must be a comparison (<=, >=, ==)")
    if kind == "numeric" and _is_relational(w.tree):
        raise ConfigError(f"Expression {text!r} must not be a comparison")
    return w.visit(w.tree)


_PLACEHOLDER = None


def _placeholder():
    """A free variable on a scratch model: references stand for it while checking
    syntax, so ``log({a} - {b})`` builds an expression instead of evaluating log(0)."""
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        m = pyo.ConcreteModel(name="syntax_check")
        m.x = pyo.Var()
        _PLACEHOLDER = m
    return _PLACEHOLDER.x


def check_syntax(text: str, kind: str = "any") -> list[str]:
    """Validate an expression without a model. Returns its references."""
    w = _Walker(text, resolve=lambda name: _placeholder())
    if kind == "relational" and not _is_relational(w.tree):
        raise ConfigError(f"Constraint {text!r} must be a comparison (<=, >=, ==)")
    if kind == "numeric" and _is_relational(w.tree):
        raise ConfigError(f"Expression {text!r} must not be a comparison")
    w.visit(w.tree)
    return list(w.refs.values())


def _unit(name: str):
    u = getattr(pyo.units, name, None)
    if u is None:
        raise ConfigError(f"Unknown unit {name!r}")
    return u


def parse_units(text: str):
    """Parse a units string ("mg/L", "kg/m**3", "dimensionless") into Pyomo units."""
    if text.strip() in ("", "dimensionless", "1"):
        return pyo.units.dimensionless
    w = _Walker(text, resolve=_unit, allow_names=True)
    return w.visit(w.tree)


def convert_value(value: float, units: str | None, component) -> float:
    """Convert ``value`` given in ``units`` to the units of ``component``."""
    if units is None:
        return float(value)
    to_units = pyo.units.get_units(component)
    if to_units is None:  # (Pyomo units can't be used in a boolean context, so no `or`)
        to_units = pyo.units.dimensionless
    return float(pyo.units.convert_value(float(value), from_units=parse_units(units), to_units=to_units))
