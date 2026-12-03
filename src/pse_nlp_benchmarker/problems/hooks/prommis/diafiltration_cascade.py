"""Hooks for config prommis.diafiltration_cascade
(prommis.nanofiltration.membrane_cascade_flowsheet.solve_diafiltration).

``solve_diafiltration.main()`` drives a ``DiafiltrationModel`` object (default
arguments: "stage" mixing, 3 stages, 10 tubes, precipitators on). These hooks rebuild
that object from main()'s parameters wherever it is needed and split main() into the
benchmark's entry steps:

    build -> initialize (initialize) -> model_scaling (setup) -> [optimize] optimize_set_up

``DiafiltrationModel.initialize`` ends with ``model_scaling``, which applies
``core.scale_model`` to the model *in place*, a structural change that every worker must
replay. ``initialize`` here therefore runs with that call disabled, and the scaling is
its own setup step right after it (same order as upstream).
"""

from __future__ import annotations

# main()'s settings (solve_diafiltration.main with no arguments)
MIXING = "stage"
NUM_STAGES = 3
NUM_TUBES = 10
FLUX = 0.1  # m3/m2/h
PRECIPITATE = True
FEED = {"solvent": 100, "Li": 1.7 * 100, "Co": 17 * 100}  # m3/h, kg/h, kg/h
DIAF = {"solvent": 30, "Li": 0.1 * 30, "Co": 0.2 * 30}
ATMOSPHERIC_PRESSURE = 101.325  # kPa
OPERATING_PRESSURE = 145  # psi
SIMPLE_COSTING = False
DIAFILTRATE_FLOW_UB = 200  # main(): m.fs.split_diafiltrate.inlet.flow_vol.setub(200)


def _df():
    from prommis.nanofiltration.membrane_cascade_flowsheet.diafiltration_flowsheet_model import (
        DiafiltrationModel,
    )

    return DiafiltrationModel(
        NS=NUM_STAGES,
        NT=NUM_TUBES,
        solutes=["Li", "Co"],
        flux=FLUX,
        sieving_coefficient={"Li": 1.3, "Co": 0.5},
        feed=FEED,
        diafiltrate=DIAF,
        precipitate=PRECIPITATE,
        precipitate_yield={
            "permeate": {"Li": 0.81, "Co": 0.01},
            "retentate": {"Li": 0.20, "Co": 0.89},
        },
    )


def build():
    """``df.build_flowsheet`` with main()'s mixing option."""
    return _df().build_flowsheet(mixing=MIXING)


def initialize(m):
    """``df.initialize`` without its final in-place ``model_scaling`` call."""
    df = _df()
    df.model_scaling = lambda m: None  # instance attribute shadows the method
    df.initialize(m, mixing=MIXING, precipitate=PRECIPITATE, info=False)


def model_scaling(m):
    """The in-place ``core.scale_model`` that ends ``df.initialize`` (structural)."""
    _df().model_scaling(m)


def optimize_set_up(m):
    """main() after initialization: ``unfix_dof``, diafiltrate flow upper bound,
    ``add_costing``, ``add_costing_objectives`` (minimize total annualized cost),
    ``add_costing_scaling`` and the precipitator recovery lower bounds (main(): 0.8
    each).

    The recovery bounds are the config Params ``benchmark.recovery_li`` /
    ``benchmark.recovery_co``: the flowsheet's ``prec_li_lb`` / ``prec_co_lb``
    (written on its own top-level Params ``m.recovery_li`` / ``m.recovery_co``) are
    replaced by the same constraints on the config Params, so a step can move them.
    """
    from pyomo.environ import Constraint

    df = _df()
    df.unfix_dof(m, mixing=MIXING, precipitate=PRECIPITATE)
    m.fs.split_diafiltrate.inlet.flow_vol.setub(DIAFILTRATE_FLOW_UB)
    df.add_costing(
        m,
        NS=NUM_STAGES,
        flux=FLUX,
        feed=FEED,
        diaf=DIAF,
        precipitate=PRECIPITATE,
        atmospheric_pressure=ATMOSPHERIC_PRESSURE,
        operating_pressure=OPERATING_PRESSURE,
        simple_costing=SIMPLE_COSTING,
    )
    df.add_costing_objectives(m)
    df.add_costing_scaling(m, NS=NUM_STAGES, simple_costing=SIMPLE_COSTING)

    b = m.benchmark
    m.recovery_li = b.recovery_li.value  # keep the flowsheet's Params consistent
    m.recovery_co = b.recovery_co.value
    m.prec_li_lb.deactivate()
    m.prec_co_lb.deactivate()
    b.prec_li_lb = Constraint(expr=m.prec_perc_li >= b.recovery_li)
    b.prec_co_lb = Constraint(expr=m.prec_perc_co >= b.recovery_co)
