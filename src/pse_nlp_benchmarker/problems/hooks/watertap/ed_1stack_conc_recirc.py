"""Hooks for watertap.ed_1stack_conc_recirc (electrodialysis_1stack_conc_recirc).

The flowsheet's ``main()`` writes the operating conditions and the optimization
set-up inline, so these hooks reproduce those lines (watertap 1.8.0) for the 1D
stack.
"""

from __future__ import annotations

from pyomo.environ import Objective


def set_operating_conditions(m, voltage=10.0, recovery=0.7):
    """main(): feed state (5.2e-4 m3/s, 2 g/L NaCl), applied voltage, water recovery,
    then ``_condition_base`` (DOF 0)."""
    from watertap.flowsheets.electrodialysis import electrodialysis_1stack_conc_recirc as fs

    init_arg = {
        ("flow_vol_phase", ("Liq")): 5.2e-4,
        ("conc_mol_phase_comp", ("Liq", "Na_+")): 34.188,
        ("conc_mol_phase_comp", ("Liq", "Cl_-")): 34.188,
    }
    m.fs.feed.properties.calculate_state(init_arg, hold_state=True)
    m.fs.EDstack.voltage_applied[0].fix(voltage)
    m.fs.recovery_vol_H2O.fix(recovery)
    fs._condition_base(m, ED_1D=True)


def optimize_set_up(m, product_conc_mol_na=1.7094):
    """main()'s optimization: minimize LCOW over applied voltage, cell pair number and
    cell length, with the product Na+ fixed at 1.7094 mol/m3 (about 100 ppm NaCl).

    The voltage upper bound is main()'s: 1.5x the voltage at which the inlet current
    density reaches the limiting current density, evaluated at the current (solved
    square) point. The integer rounding re-solve of main() is left out.
    """
    ed = m.fs.EDstack
    ulim = (
        ed.voltage_x[0, 0].value
        / ed.current_density_x[0, 0].value
        * ed.current_dens_lim_x[0, 0].value
        * 1.5
    )
    ed.voltage_applied[0].unfix()
    ed.voltage_applied[0].setlb(0.1)
    ed.voltage_applied[0].setub(ulim)
    ed.cell_pair_num.unfix()
    ed.cell_pair_num.setlb(10)
    ed.cell_pair_num.setub(1000)
    ed.cell_length.unfix()
    m.fs.prod.properties[0].conc_mol_phase_comp["Liq", "Na_+"].fix(product_conc_mol_na)
    m.fs.objective = Objective(expr=m.fs.costing.LCOW)
