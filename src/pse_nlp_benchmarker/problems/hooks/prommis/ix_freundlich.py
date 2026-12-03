"""Hooks for prommis.ix_freundlich (ion_exchange.ix_freundlich_multicomponent_example)."""

from __future__ import annotations

#: main()'s example settings
RESIN = "S950"
TARGET_COMPONENT = "La"
NUM_TRAPS = 30
C_TRAP_MIN = 1e-3
REGENERANT = "single_use"
HAZARDOUS_WASTE = False


def _data_files():
    import os

    from prommis.ion_exchange import ix_freundlich_multicomponent_example as ex

    path = os.path.join(os.path.dirname(os.path.realpath(ex.__file__)), "data")
    return {
        "resin_file": os.path.join(path, "resin_data.json"),
        "comp_prop_file": os.path.join(path, "properties_data.json"),
        "parmest_file": os.path.join(path, "parmest_data.json"),
        "curve_file": os.path.join(path, "breakthrough_literature_data.csv"),
    }


def setup_model(m):
    """main()'s structural setup, in its order: add_data -> build_clark -> set_bounds
    -> set_operating_conditions, with main()'s settings (resin S950, target La, 30
    trapezoids, single-use regenerant). It only needs the data file paths, which
    main() computes from the module location."""
    import pandas as pd

    from prommis.ion_exchange import ix_freundlich_multicomponent_example as ex

    files = _data_files()
    ex.add_data(m, resin=RESIN, curve_data=pd.read_csv(files["curve_file"]),
                resin_file=files["resin_file"], comp_prop_file=files["comp_prop_file"],
                parmest_file=files["parmest_file"])
    ex.build_clark(m, resin=RESIN, regenerant=REGENERANT, target_component=TARGET_COMPONENT,
                   num_traps=NUM_TRAPS, c_trap_min=C_TRAP_MIN, resin_file=files["resin_file"],
                   hazardous_waste=HAZARDOUS_WASTE)
    ex.set_bounds(m)
    ex.set_operating_conditions(m, parmest_data=m.fs.parmest_data,
                                target_component=TARGET_COMPONENT, resin=RESIN)


def solve_initialization(m):
    """main()'s first solve, before costing is added (``model_solve``, ipopt_v2)."""
    import pyomo.environ as pyo

    from prommis.ion_exchange import ix_freundlich_multicomponent_example as ex

    pyo.assert_optimal_termination(ex.model_solve(m))


def run_optimization(m):
    """main()'s ``run_optimization`` with its target component (La)."""
    from prommis.ion_exchange import ix_freundlich_multicomponent_example as ex

    ex.run_optimization(m, target_component=TARGET_COMPONENT)


def add_feed_scale(m):
    """Add ``fs.feed_scale``: one fixed variable that scales the whole column feed.

    ``set_operating_conditions`` fixes the inlet molar flow of water and of each REE.
    They are unfixed here and tied to their base values times ``fs.feed_scale``
    (fixed at 1), so the step track changes the feed flow rate at constant feed
    concentrations through one variable. At 1 it is main()'s problem.
    """
    import pyomo.environ as pyo

    fs = m.fs
    flows = fs.unit_ix.process_flow.properties_in[0].flow_mol_phase_comp
    idx = [i for i in flows if flows[i].fixed]
    base = {i: pyo.value(flows[i]) for i in idx}
    units = pyo.units.get_units(flows[idx[0]])
    fs.feed_scale = pyo.Var(initialize=1.0, bounds=(0, None), units=pyo.units.dimensionless,
                            doc="column feed flow relative to the example's base feed")
    fs.feed_scale.fix(1.0)
    fs.feed_base_flow_mol = pyo.Param(idx, initialize=base, units=units,
                                      doc="base inlet molar flows")

    @fs.Constraint(idx)
    def feed_scale_constraint(b, p, j):
        return flows[p, j] == b.feed_base_flow_mol[p, j] * b.feed_scale

    for i in idx:
        flows[i].unfix()
