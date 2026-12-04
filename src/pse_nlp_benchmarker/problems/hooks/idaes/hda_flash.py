"""Hooks for config idaes.hda_flash
(idaes_examples.notebooks.docs.flowsheets.hda_flowsheets_for_costing_notebook.hda_with_flash,
as used by the hda_flowsheet_with_costing notebook).

Order (upstream): ``hda_with_flash()`` builds the flowsheet and sets its inputs,
initializes it by sequential decomposition, and solves it; the notebook then adds the
operating-cost expressions and SSLW capital costing and solves again with
``get_solver()``. ``build`` and ``initialize`` run the upstream function itself, split at
its initialization (see ``hda_common``); ``add_costing`` is the notebook's costing cells.
"""

from __future__ import annotations

from .hda_common import build_until_initialization, run_deferred_initialization, solve_ground_truth


def build():
    """hda_with_flash(): build + inputs, stopped before its sequential-decomposition run."""
    return build_until_initialization("hda_with_flash")


def initialize(m):
    """hda_with_flash()'s ``seq.run(m, function)`` (Wegstein, 3 iterations)."""
    run_deferred_initialization(m)


def solve(m):
    """hda_with_flash()'s full-flowsheet solve.

    Upstream uses ``SolverFactory("ipopt")`` with ``tol=1e-6, max_iter=5000``; here the
    ground truth ``get_solver()`` (tol 1e-6, max_iter 200, gradient-based scaling, which is
    also Ipopt's default) solves it.
    """
    solve_ground_truth(m)


def add_costing(m):
    """The costing notebook's cells for the two-flash flowsheet (model ``m``)."""
    from idaes.core import UnitModelCostingBlock
    from idaes.core.util.constants import Constants
    from idaes.models.costing.SSLW import (
        HeaterMaterial,
        HeaterSource,
        SSLWCosting,
        SSLWCostingData,
        VesselMaterial,
    )
    from idaes.models.unit_models import Flash, StoichiometricReactor
    from pyomo.environ import Constraint, Expression, Var
    from pyomo.environ import units as pyunits

    # Operating costs for HDA with second flash (model m)
    m.fs.cooling_cost = Expression(
        expr=0.212e-7 * (-m.fs.F101.heat_duty[0]) + 0.212e-7 * (-m.fs.R101.heat_duty[0])
    )
    m.fs.heating_cost = Expression(
        expr=2.2e-7 * m.fs.H101.heat_duty[0] + 1.9e-7 * m.fs.F102.heat_duty[0]
    )
    m.fs.operating_cost = Expression(
        expr=(3600 * 24 * 365 * (m.fs.heating_cost + m.fs.cooling_cost))
    )

    m.fs.costing = SSLWCosting()

    m.fs.H101.costing = UnitModelCostingBlock(
        flowsheet_costing_block=m.fs.costing,
        costing_method=SSLWCostingData.cost_fired_heater,
        costing_method_arguments={
            "material_type": HeaterMaterial.CarbonSteel,
            "heat_source": HeaterSource.Fuel,
        },
    )

    unit_class_mapping = {
        m.fs.R101: StoichiometricReactor,
        m.fs.F101: Flash,
        m.fs.F102: Flash,
    }
    for unit in [m.fs.R101, m.fs.F101, m.fs.F102]:
        unit_class = unit_class_mapping[unit]
        if not hasattr(unit, "diameter"):
            unit.diameter = Var(initialize=1, units=pyunits.m)
        if not hasattr(unit, "length"):
            unit.length = Var(initialize=1, units=pyunits.m)
        if hasattr(unit, "volume"):  # if volume exists, set diameter from volume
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


def optimize_set_up(m):
    """The HDA tutorial's optimization (idaes_examples tut/core/hda_flowsheet.py).

    Minimize operating cost: free the H101 outlet temperature, the R101 heat duty (the
    R101 outlet temperature is fixed at 600 K instead), both flash temperatures and the
    F102 pressure drop (4 DOF), with the tutorial's bounds and its F101 overhead benzene
    loss <= 20 %. ``m.fs.purity`` is the tutorial's expression. The config adds the
    tutorial's other two constraints with parameters: benzene vapor product from F102
    >= product_min (0.15 mol/s in the tutorial) and purity >= 0.80. Bounds are set before the variables
    are unfixed by the config, which re-states them.
    """
    from pyomo.environ import Constraint, Expression, Objective

    m.fs.purity = Expression(
        expr=m.fs.F102.control_volume.properties_out[0].flow_mol_phase_comp["Vap", "benzene"]
        / (
            m.fs.F102.control_volume.properties_out[0].flow_mol_phase_comp["Vap", "benzene"]
            + m.fs.F102.control_volume.properties_out[0].flow_mol_phase_comp["Vap", "toluene"]
        )
    )
    m.fs.objective = Objective(expr=m.fs.operating_cost)

    m.fs.H101.outlet.temperature.unfix()
    m.fs.R101.heat_duty.unfix()
    m.fs.R101.outlet.temperature.fix(600)
    m.fs.F101.vap_outlet.temperature.unfix()
    m.fs.F102.vap_outlet.temperature.unfix()
    m.fs.F102.deltaP.unfix()

    m.fs.H101.outlet.temperature[0].setlb(500)
    m.fs.H101.outlet.temperature[0].setub(600)
    m.fs.F101.vap_outlet.temperature[0].setlb(298.0)
    m.fs.F101.vap_outlet.temperature[0].setub(450.0)
    m.fs.F102.vap_outlet.temperature[0].setlb(298.0)
    m.fs.F102.vap_outlet.temperature[0].setub(450.0)
    m.fs.F102.vap_outlet.pressure[0].setlb(105000)
    m.fs.F102.vap_outlet.pressure[0].setub(110000)

    m.fs.overhead_loss = Constraint(
        expr=m.fs.F101.control_volume.properties_out[0].flow_mol_phase_comp["Vap", "benzene"]
        <= 0.20 * m.fs.R101.control_volume.properties_out[0].flow_mol_phase_comp["Vap", "benzene"]
    )
