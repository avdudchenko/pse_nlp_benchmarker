"""Hooks for config idaes.mb_methane_combustion
(idaes.models_extra.gas_solid_contactors.flowsheets.ss_MB_methane_combustion).

``main()`` builds, specifies, scales, initializes and solves in one function. These
hooks split it at those points, in main()'s order and with main()'s values:
``build`` -> ``set_inputs`` -> ``calculate_scaling_factors`` -> ``initialize``; the
final solve is the benchmark's square solve. The initialization keeps upstream's
``optarg={"tol": 1e-5}``; upstream's final solve also passes ``tol=1e-5``, but the
benchmark's square solve uses the ground truth (vanilla ``get_solver()``) unchanged.
"""

from __future__ import annotations

from .gas_solid_common import calculate_scaling_factors, new_flowsheet, property_blocks, state_args

__all__ = ["build", "set_inputs", "calculate_scaling_factors", "initialize"]

GAS_COMPONENTS = ("CH4", "CO2", "H2O")


def build():
    """main(): flowsheet, methane / iron-OC reduction property packages, and the
    moving bed reactor (dae.collocation, default discretization)."""
    from idaes.models_extra.gas_solid_contactors.unit_models.moving_bed import MBR

    m = new_flowsheet()
    property_blocks(m, "methane_iron_OC_reduction")
    m.fs.MB = MBR(
        transformation_method="dae.collocation",
        gas_phase_config={"property_package": m.fs.gas_properties},
        solid_phase_config={
            "property_package": m.fs.solid_properties,
            "reaction_package": m.fs.hetero_reactions,
        },
    )
    return m


def set_inputs(m):
    """main(): fix the bed geometry and the gas and solid inlets."""
    b = m.fs.MB
    b.bed_diameter.fix(6.5)  # m
    b.bed_height.fix(5)  # m

    b.gas_inlet.flow_mol[0].fix(128.20513)  # mol/s
    b.gas_inlet.temperature[0].fix(298.15)  # K
    b.gas_inlet.pressure[0].fix(2.00e5)  # Pa
    b.gas_inlet.mole_frac_comp[0, "CO2"].fix(0.02499)
    b.gas_inlet.mole_frac_comp[0, "H2O"].fix(0.00001)
    b.gas_inlet.mole_frac_comp[0, "CH4"].fix(0.975)

    b.solid_inlet.flow_mass[0].fix(591.4)  # kg/s
    b.solid_inlet.particle_porosity[0].fix(0.27)
    b.solid_inlet.temperature[0].fix(1183.15)  # K
    b.solid_inlet.mass_frac_comp[0, "Fe2O3"].fix(0.45)
    b.solid_inlet.mass_frac_comp[0, "Fe3O4"].fix(1e-9)
    b.solid_inlet.mass_frac_comp[0, "Al2O3"].fix(0.55)


def initialize(m):
    """main(): ``m.fs.MB.initialize`` with ``optarg={"tol": 1e-5}`` and state
    arguments from the inlets, exactly as upstream."""
    gas, solid = state_args(m.fs.MB, GAS_COMPONENTS)
    m.fs.MB.initialize(optarg={"tol": 1e-5}, gas_phase_state_args=gas, solid_phase_state_args=solid)
