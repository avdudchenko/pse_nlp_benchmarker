"""Hooks for prommis.flotation_kinetic (Mountain Pass flotation, kinetic cell-balance banks)."""

from __future__ import annotations


def add_feed_scale(m):
    """Add ``fs.feed_scale``: one fixed variable that scales the whole fresh feed.

    ``set_model_inputs`` fixes the five fresh-feed component mass flows on
    ``fs.conditioning``. They are unfixed here and tied to their base values times
    ``fs.feed_scale`` (fixed at 1), so the step track can change plant throughput
    through a single fixed variable at constant feed assay. At ``feed_scale`` = 1 the
    problem is the flowsheet's own square problem.
    """
    import pyomo.environ as pyo

    fs = m.fs
    state = fs.conditioning.properties[0]
    flows = state.flow_mass_comp
    base = {c: pyo.value(flows[c]) for c in flows}
    units = pyo.units.get_units(flows[next(iter(base))])
    fs.feed_scale = pyo.Var(initialize=1.0, bounds=(0, None), units=pyo.units.dimensionless,
                            doc="fresh feed rate relative to the flowsheet's base feed")
    fs.feed_scale.fix(1.0)
    fs.feed_base_flow_mass_comp = pyo.Param(list(base), initialize=base, units=units,
                                            doc="base fresh-feed component mass flows")

    @fs.Constraint(list(base))
    def feed_scale_constraint(b, c):
        return flows[c] == b.feed_base_flow_mass_comp[c] * b.feed_scale

    for c in base:
        flows[c].unfix()


def scale_arc_flow_equalities(m):
    """The scaling ``solve_model`` applies before its solve: expanded arc
    flow-equality constraints scaled by their current nominal values."""
    from prommis.flotation import mountain_pass_flotation_kinetic_cell_balance_flowsheet as fsm

    fsm._scale_network_arc_flow_equalities(m)
