"""Hooks for the methanol synthesis config idaes.methanol
(idaes_examples.notebooks.docs.flowsheets.methanol_flowsheet).

The module's ``main(m)`` runs ``build_model``, ``set_inputs``, ``scale_flowsheet``,
``initialize_flowsheet``, a solve, ``add_costing`` and a second solve, then set up and
solve the revenue maximization. The config calls the module functions directly; these
hooks cover the parts of ``main`` that are not functions of their own.
"""

from __future__ import annotations


def build():
    """main()'s caller: ``m = ConcreteModel(); build_model(m)``."""
    from idaes_examples.notebooks.docs.flowsheets.methanol_flowsheet import build_model
    from pyomo.environ import ConcreteModel

    m = ConcreteModel()
    build_model(m)
    return m


def solve_ground_truth(m):
    """main()'s ``solver.solve(m)`` with IDAES ``get_solver()`` (the ground truth).

    main() sets ``solver.options = {"tol": 1e-6, "max_iter": 500}`` (the notebook uses
    max_iter 100), which replaces get_solver()'s options; with Ipopt's own default
    scaling (gradient-based) that is the ground truth except for max_iter.
    """
    from idaes.core.solvers import get_solver
    from pyomo.environ import TerminationCondition

    results = get_solver().solve(m)
    if results.solver.termination_condition != TerminationCondition.optimal:
        raise RuntimeError(f"get_solver() did not solve the flowsheet: {results.solver.termination_condition}")


def optimize_set_up(m):
    """main()'s "Set up Optimization Problem (Maximize Revenue)" block, without its solve.

    The objective (``m.fs.objective``, maximize sales - operating cost - annualized
    capital cost - raw materials, /1e3) is created by ``add_costing``. Frees the reactor
    conversion (0.75-0.85) and outlet temperature (405-505 K), the turbine pressure drop
    (outlet 10-40.8 bar), the cooler outlet temperature (325.7-480 K) and the flash
    pressure drop (flash isothermal).
    """
    from pyomo.environ import Constraint
    from pyomo.environ import units as pyunits

    m.fs.R101.conversion.unfix()
    m.fs.R101.conversion_lb = Constraint(expr=m.fs.R101.conversion >= 0.75)
    m.fs.R101.conversion_ub = Constraint(expr=m.fs.R101.conversion <= 0.85)
    m.fs.R101.outlet_temp.deactivate()
    m.fs.R101.outlet_t_lb = Constraint(
        expr=m.fs.R101.control_volume.properties_out[0.0].temperature >= 405 * pyunits.K
    )
    m.fs.R101.outlet_t_ub = Constraint(
        expr=m.fs.R101.control_volume.properties_out[0.0].temperature <= 505 * pyunits.K
    )

    # Optimize turbine work (or delta P)
    m.fs.T101.deltaP.unfix()  # optimize turbine work recovery/pressure drop
    m.fs.T101.outlet_p_lb = Constraint(
        expr=m.fs.T101.outlet.pressure[0] >= 10e5 * pyunits.Pa
    )
    m.fs.T101.outlet_p_ub = Constraint(
        expr=m.fs.T101.outlet.pressure[0] <= 51e5 * 0.8 * pyunits.Pa
    )

    # Optimize Cooler outlet temperature - unfix cooler outlet temperature
    m.fs.H102.outlet_temp.deactivate()
    m.fs.H102.outlet_t_lb = Constraint(
        expr=m.fs.H102.control_volume.properties_out[0.0].temperature
        >= 407.15 * 0.8 * pyunits.K
    )
    m.fs.H102.outlet_t_ub = Constraint(
        expr=m.fs.H102.control_volume.properties_out[0.0].temperature <= 480 * pyunits.K
    )

    m.fs.F101.deltaP.unfix()  # allow pressure change in streams

    m.fs.F101.isothermal = Constraint(
        expr=m.fs.F101.control_volume.properties_out[0].temperature
        == m.fs.F101.control_volume.properties_in[0].temperature
    )

