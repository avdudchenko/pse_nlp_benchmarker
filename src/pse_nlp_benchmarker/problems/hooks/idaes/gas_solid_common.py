"""Shared pieces of the IDAES gas-solid contactor flowsheet hooks
(idaes.models_extra.gas_solid_contactors.flowsheets).

Each of those flowsheets has a single ``main()`` that builds the reactor, fixes the
design and inlet variables, applies ``iscale.calculate_scaling_factors``, initializes
the reactor with state arguments taken from the inlets, and solves with IDAES
``get_solver()``. The per-flowsheet hook modules split ``main()`` at those points, in
the same order and with the same values, so the benchmark can cache the initialized
state and replay only the structural steps.
"""

from __future__ import annotations


def property_blocks(m, props_module: str):
    """main(): gas, solid and heterogeneous reaction parameter blocks from
    ``idaes.models_extra.gas_solid_contactors.properties.<props_module>``."""
    import importlib

    base = "idaes.models_extra.gas_solid_contactors.properties." + props_module
    gas = importlib.import_module(base + ".gas_phase_thermo")
    solid = importlib.import_module(base + ".solid_phase_thermo")
    rxn = importlib.import_module(base + ".hetero_reactions")
    m.fs.gas_properties = gas.GasPhaseParameterBlock()
    m.fs.solid_properties = solid.SolidPhaseParameterBlock()
    m.fs.hetero_reactions = rxn.HeteroReactionParameterBlock(
        solid_property_package=m.fs.solid_properties,
        gas_property_package=m.fs.gas_properties,
    )


def new_flowsheet():
    """main(): ConcreteModel with a steady-state FlowsheetBlock."""
    from idaes.core import FlowsheetBlock
    from pyomo.environ import ConcreteModel

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    return m


def calculate_scaling_factors(m):
    """main(): ``iscale.calculate_scaling_factors(m)`` (scaling factors and the
    reactor models' constraint scaling transforms), applied before initialization."""
    from idaes.core.util import scaling as iscale

    iscale.calculate_scaling_factors(m)


def state_args(blk, gas_components):
    """main()'s initialization state arguments: gas states start at the solid inlet
    temperature (the solids' thermal mass dominates), solids at the solid inlet."""
    gas = {
        "flow_mol": blk.gas_inlet.flow_mol[0].value,
        "temperature": blk.solid_inlet.temperature[0].value,
        "pressure": blk.gas_inlet.pressure[0].value,
        "mole_frac": {j: blk.gas_inlet.mole_frac_comp[0, j].value for j in gas_components},
    }
    solid = {
        "flow_mass": blk.solid_inlet.flow_mass[0].value,
        "particle_porosity": blk.solid_inlet.particle_porosity[0].value,
        "temperature": blk.solid_inlet.temperature[0].value,
        "mass_frac": {j: blk.solid_inlet.mass_frac_comp[0, j].value for j in ("Fe2O3", "Fe3O4", "Al2O3")},
    }
    return gas, solid
