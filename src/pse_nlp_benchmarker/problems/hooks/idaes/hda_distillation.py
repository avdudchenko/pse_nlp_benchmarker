"""Hooks for config idaes.hda_distillation
(idaes_examples.notebooks.docs.flowsheets.hda_flowsheets_for_costing_notebook.hda_with_distillation).

Order (upstream, one function): build the flowsheet, set inputs and scaling factors,
initialize by sequential decomposition, solve with ``get_solver()``; add the
``TrayColumn`` D101, propagate its feed, fix its specifications, scale and initialize it,
solve again; add operating-cost expressions and SSLW capital costing and solve a third
time. ``build`` and ``initialize`` run the upstream function itself up to and including
its initialization (see ``hda_common``). The rest of the function is copied below,
split into its structural parts (``add_column``, ``add_costing``: setup steps) and its
value-only parts (``initialize_column``, the solves: initialize steps), in upstream
order.
"""

from __future__ import annotations

from .hda_common import build_until_initialization, run_deferred_initialization, solve_ground_truth


def build():
    """hda_with_distillation(): build + inputs + scaling, stopped before its sequential-decomposition run."""
    return build_until_initialization("hda_with_distillation")


def initialize(m):
    """hda_with_distillation()'s ``seq.run(m, function)`` (Wegstein, 3 iterations)."""
    run_deferred_initialization(m)


def solve(m):
    """hda_with_distillation()'s solves: ``get_solver()``, i.e. the ground truth."""
    solve_ground_truth(m)


def add_column(m):
    """Add D101 (10 trays, feed tray 5, total condenser at bubble point), connect it to
    H102, propagate the feed, fix reflux 0.5, boilup 0.5, condenser 1.5 bar, set the
    heat-duty scaling factors and calculate D101's scaling factors (upstream code)."""
    import logging
    from io import StringIO

    import idaes.core.util.scaling as iscale
    from idaes.core.util.initialization import propagate_state
    from idaes.models_extra.column_models.condenser import CondenserType, TemperatureSpec
    from idaes.models_extra.column_models.tray_column import TrayColumn
    from pyomo.common.log import LoggingIntercept
    from pyomo.environ import TransformationFactory
    from pyomo.environ import units as pyunits
    from pyomo.network import Arc

    stream = StringIO()
    with LoggingIntercept(stream, "pyomo.core", logging.WARNING):
        m.fs.D101 = TrayColumn(
            number_of_trays=10,
            feed_tray_location=5,
            condenser_type=CondenserType.totalCondenser,
            condenser_temperature_spec=TemperatureSpec.atBubblePoint,
            property_package=m.fs.BT_params,
        )

    m.fs.s11 = Arc(source=m.fs.H102.outlet, destination=m.fs.D101.feed)

    TransformationFactory("network.expand_arcs").apply_to(m)

    propagate_state(m.fs.s11)

    m.fs.D101.condenser.reflux_ratio.fix(0.5 * pyunits.dimensionless)
    m.fs.D101.reboiler.boilup_ratio.fix(0.5 * pyunits.dimensionless)
    m.fs.D101.condenser.condenser_pressure.fix(150000 * pyunits.Pa)

    iscale.set_scaling_factor(m.fs.D101.condenser.control_volume.heat, 1e-2)
    iscale.set_scaling_factor(m.fs.D101.reboiler.control_volume.heat, 1e-2)
    iscale.calculate_scaling_factors(m.fs.D101)


def initialize_column(m):
    """``m.fs.D101.initialize(outlvl=...)`` (upstream, tee=False -> ERROR)."""
    import idaes.logger as idaeslog

    m.fs.D101.initialize(outlvl=idaeslog.ERROR)


def add_costing(m):
    """hda_with_distillation()'s operating-cost expressions and SSLW capital costing."""
    from idaes.core import UnitModelCostingBlock
    from idaes.core.util.constants import Constants
    from idaes.models.costing.SSLW import (
        HeaterMaterial,
        HeaterSource,
        SSLWCosting,
        SSLWCostingData,
        TrayMaterial,
        TrayType,
        VesselMaterial,
    )
    from idaes.models.unit_models import CSTR, Flash
    from pyomo.environ import Constraint, Expression, Param, Var
    from pyomo.environ import units as pyunits

    m.fs.cooling_cost = Expression(
        expr=0.25e-7 * (-m.fs.F101.heat_duty[0])
        + 0.2e-7 * (-m.fs.D101.condenser.heat_duty[0])
    )
    m.fs.heating_cost = Expression(
        expr=2.2e-7 * m.fs.H101.heat_duty[0]
        + 1.2e-7 * m.fs.H102.heat_duty[0]
        + 1.9e-7 * m.fs.D101.reboiler.heat_duty[0]
    )
    m.fs.operating_cost = Expression(
        expr=(3600 * 24 * 365 * (m.fs.heating_cost + m.fs.cooling_cost))
    )

    m.fs.costing = SSLWCosting()

    for unit in [m.fs.H101, m.fs.H102]:
        unit.costing = UnitModelCostingBlock(
            flowsheet_costing_block=unit.parent_block().costing,
            costing_method=SSLWCostingData.cost_fired_heater,
            costing_method_arguments={
                "material_type": HeaterMaterial.CarbonSteel,
                "heat_source": HeaterSource.Fuel,
            },
        )

    unit_class_mapping = {m.fs.R101: CSTR, m.fs.F101: Flash}
    for unit in [m.fs.R101, m.fs.F101]:
        unit_class = unit_class_mapping[unit]
        if not hasattr(unit, "diameter"):
            unit.diameter = Var(initialize=1, units=pyunits.m)
        if not hasattr(unit, "length"):
            unit.length = Var(initialize=1, units=pyunits.m)
        if hasattr(unit, "volume"):  # if vol exists, set diameter from vol
            unit.volume_eq = Constraint(
                expr=unit.volume[0] == unit.length * unit.diameter**2 * 0.25 * Constants.pi
            )
        else:  # fix diameter directly
            unit.diameter.fix(0.2214 * pyunits.m)
        unit.L_over_D = Constraint(expr=unit.length == 3 * unit.diameter)
        unit.costing = UnitModelCostingBlock(
            flowsheet_costing_block=unit.parent_block().costing,
            costing_method=SSLWCostingData.unit_mapping[unit_class],
            costing_method_arguments={
                "material_type": VesselMaterial.CarbonSteel,
                "shell_thickness": 1.25 * pyunits.inch,
            },
        )

    m.fs.D101.diameter = Param(initialize=0.1715, units=pyunits.m)
    m.fs.D101.length = Param(initialize=0.8575, units=pyunits.m)
    m.fs.D101.costing = UnitModelCostingBlock(
        flowsheet_costing_block=m.fs.costing,
        costing_method=SSLWCostingData.cost_vertical_vessel,
        costing_method_arguments={
            "material_type": VesselMaterial.CarbonSteel,
            "shell_thickness": 1.25 * pyunits.inch,
            "include_platforms_ladders": True,
            "number_of_trays": m.fs.D101.config.number_of_trays,
            "tray_material": TrayMaterial.CarbonSteel,
            "tray_type": TrayType.Sieve,
        },
    )


def optimize_set_up(m):
    """The optimization of the HDA-with-distillation notebook
    (notebooks/docs/flowsheets/hda_flowsheet_with_distillation, solved there with
    ``get_solver()``).

    Minimize operating cost + the notebook's capital cost (1e5 x R101 volume) over the
    H101 outlet temperature, R101 conversion, F101 vapor temperature, H102 outlet
    temperature, condenser pressure, reflux and boilup ratios (7 DOF), with the
    notebook's bounds, F101 overhead benzene loss <= 20 % and distillate flow >= 0.18
    mol/s. The notebook's distillate benzene purity limit (>= 0.99) is added by the
    config with a parameter. The SSLW costing stays in the model but is not in the
    objective, as in the notebook's formulation.
    """
    from pyomo.environ import Constraint, Expression, Objective

    m.fs.capital_cost = Expression(expr=1e5 * m.fs.R101.volume[0])
    m.fs.objective = Objective(expr=m.fs.operating_cost + m.fs.capital_cost)

    m.fs.H101.outlet.temperature.unfix()
    m.fs.R101.conversion.unfix()
    m.fs.F101.vap_outlet.temperature.unfix()
    m.fs.D101.condenser.condenser_pressure.unfix()
    m.fs.D101.condenser.reflux_ratio.unfix()
    m.fs.D101.reboiler.boilup_ratio.unfix()
    m.fs.H102.outlet.temperature.unfix()

    m.fs.H101.outlet.temperature[0].setlb(500)
    m.fs.H101.outlet.temperature[0].setub(600)
    m.fs.R101.outlet.temperature[0].setlb(600)
    m.fs.R101.outlet.temperature[0].setub(900)
    m.fs.R101.volume[0].setlb(0)
    m.fs.F101.vap_outlet.temperature[0].setlb(298)
    m.fs.F101.vap_outlet.temperature[0].setub(450.0)
    m.fs.H102.outlet.temperature[0].setlb(350)
    m.fs.H102.outlet.temperature[0].setub(400)
    m.fs.D101.condenser.condenser_pressure.setlb(101325)
    m.fs.D101.condenser.condenser_pressure.setub(150000)
    m.fs.D101.condenser.reflux_ratio.setlb(0.1)
    m.fs.D101.condenser.reflux_ratio.setub(5)
    m.fs.D101.reboiler.boilup_ratio.setlb(0.1)
    m.fs.D101.reboiler.boilup_ratio.setub(5)

    m.fs.overhead_loss = Constraint(
        expr=m.fs.F101.vap_outlet.flow_mol_phase_comp[0, "Vap", "benzene"]
        <= 0.20 * m.fs.R101.outlet.flow_mol_phase_comp[0, "Vap", "benzene"]
    )
    m.fs.product_flow = Constraint(expr=m.fs.D101.condenser.distillate.flow_mol[0] >= 0.18)
