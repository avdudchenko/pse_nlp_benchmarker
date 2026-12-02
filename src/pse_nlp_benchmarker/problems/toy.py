"""A tiny flowsheet-shaped model for testing the pipeline without WaterTAP.

Square problem: ``x^2 + y^2 = feed``, ``x - y = 0.5``, ``product = 2x + 1``, with
``feed`` fixed. The optimize section in ``configs/test/toy.json`` frees ``feed``,
limits ``x <= x_max``, and maximizes ``fs.value`` (added by the ``add_value`` hook).

``set_operating_conditions`` creates a component on demand, the same way IDAES
property packages do. That checks that ``setup`` steps are replayed before a state is
restored.
"""

import pyomo.environ as pyo
import idaes.core.util.scaling as iscale


def build():
    m = pyo.ConcreteModel()
    m.fs = pyo.Block()
    m.fs.feed = pyo.Var(initialize=1.0, bounds=(0, 100))
    m.fs.x = pyo.Var(initialize=1.0, bounds=(0, 10))
    m.fs.y = pyo.Var(initialize=1.0, bounds=(0, 10))
    m.fs.c1 = pyo.Constraint(expr=m.fs.x**2 + m.fs.y**2 == m.fs.feed)
    m.fs.c2 = pyo.Constraint(expr=m.fs.x - m.fs.y == 0.5)
    return m


def set_operating_conditions(m, feed=4.0):
    m.fs.feed.fix(feed)
    # an "on demand" property: only exists once operating conditions are set
    m.fs.product = pyo.Var(initialize=1.0)
    m.fs.c3 = pyo.Constraint(expr=m.fs.product == 2 * m.fs.x + 1)
    iscale.set_scaling_factor(m.fs.x, 2.0)


def initialize(m):
    # Pure-Python "initialization", so tests need no solver.
    m.fs.x.set_value(1.6)
    m.fs.y.set_value(1.1)
    m.fs.product.set_value(4.2)


def add_value(m, weight=1.0):
    """Hook used by the optimize section: adds the quantity to maximize."""
    m.fs.value = pyo.Expression(expr=weight * m.fs.feed)
