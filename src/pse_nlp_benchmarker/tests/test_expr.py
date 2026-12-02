import pytest
import pyomo.environ as pyo

from pse_nlp_benchmarker.problems.config import ConfigError
from pse_nlp_benchmarker.problems.expr import (
    check_syntax,
    convert_value,
    parse_expression,
    parse_units,
    references,
)


@pytest.fixture
def m():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=2.0)
    m.y = pyo.Var(["a", "b"], initialize=3.0)
    m.p = pyo.Param(initialize=0.5, mutable=True)
    return m


def resolver(m):
    table = {"x": m.x, "y[a]": m.y["a"], "y[b]": m.y["b"], "p": m.p}
    return lambda name: table[name]


@pytest.mark.unit
def test_references():
    assert references("{fs.a[0.0,Liq,H2O]} <= { target }") == ["fs.a[0.0,Liq,H2O]", "target"]


@pytest.mark.unit
def test_numeric_expression(m):
    e = parse_expression("2 * {x} ** 2 - {y[a]} / {p} + sqrt({y[b]}) + log(exp(1))", resolver(m), kind="numeric")
    assert pyo.value(e) == pytest.approx(8 - 6 + 3**0.5 + 1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "text,lo,body_val,hi",
    [("{x} <= {p}", None, None, None), ("{x} >= 1", None, None, None), ("0 <= {x} <= 5", 0, 2.0, 5)],
)
def test_relational_expressions(m, text, lo, body_val, hi):
    m.c = pyo.Constraint(expr=parse_expression(text, resolver(m), kind="relational"))
    if lo is not None:
        assert pyo.value(m.c.lower) == lo and pyo.value(m.c.upper) == hi


@pytest.mark.unit
def test_kind_is_enforced(m):
    with pytest.raises(ConfigError, match="must be a comparison"):
        parse_expression("{x} + 1", resolver(m), kind="relational")
    with pytest.raises(ConfigError, match="must not be a comparison"):
        parse_expression("{x} <= 1", resolver(m), kind="numeric")


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('echo hi')",
        "{x}.__class__",
        "().__class__.__bases__[0].__subclasses__()",
        "open('f')",
        "eval('1')",
        "lambda: 1",
        "[1, 2]",
        "{x} if 1 else 2",
        "'string'",
        "True",
        "x",  # bare name: must use braces
        "{x}[0]",
        "log({x}, 10)",
        "sqrt(x={x})",
        "f'{1}'",
        "{x} and {x}",
        "1 < {x} > 0",
        "{x} != 1",
        "[c for c in ()]",
        "(yield)",
    ],
)
def test_code_injection_and_unsupported_syntax_rejected(m, text):
    with pytest.raises(ConfigError):
        parse_expression(text, resolver(m))


@pytest.mark.unit
def test_check_syntax_without_model():
    assert check_syntax("{fs.a} <= {lim}", kind="relational") == ["fs.a", "lim"]
    with pytest.raises(ConfigError):
        check_syntax("{fs.a} <= ", kind="relational")


@pytest.mark.unit
def test_units():
    assert str(parse_units("mg/L")) == str(pyo.units.mg / pyo.units.L)
    m = pyo.ConcreteModel()
    m.c = pyo.Var(units=pyo.units.kg / pyo.units.m**3)
    m.t = pyo.Var(units=pyo.units.s)
    m.d = pyo.Var()
    assert convert_value(50, "mg/L", m.c) == pytest.approx(0.05)
    assert convert_value(10, "min", m.t) == pytest.approx(600)
    assert convert_value(0.3, None, m.d) == 0.3
    assert convert_value(0.3, "dimensionless", m.d) == 0.3
    with pytest.raises(ConfigError, match="Unknown unit"):
        parse_units("furlongs_per_fortnight")
    with pytest.raises(ConfigError):
        parse_units("__import__('os')")
