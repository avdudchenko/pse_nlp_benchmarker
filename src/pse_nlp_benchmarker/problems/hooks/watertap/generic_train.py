"""Hooks for watertap.generic_train (generic_desalination_train.generic_train).

Each hook is called as ``fn(m, **kwargs)`` from the problem config.
"""
from __future__ import annotations


def generic_train_main_specs(m):
    """Apply the operating specs that generic_train.main() sets after initialize().

    ``generic_train.initialize`` ends by unfixing every desalter recovery and solving
    the LCOW optimization. ``main()`` then fixes the specs below, which makes the
    problem square again (DOF 0). They are value and fixed-flag changes only, so this
    runs as an ``initialize`` step. Values are copied from watertap 1.8 ``main()``.
    """
    fs = m.fs
    fs.Pretreatment.separator.component_removal_percent["X"].fix(50)
    fs.Pretreatment.separator.separation_cost["X"].fix(0.5)
    fs.Valorizer.separator.product_value["X"].fix(1)
    fs.Valorizer.separator.component_removal_percent["X"].fix(50)
    fs.Desal_1.desalter.water_recovery.fix(80)
    fs.Desal_2.desalter.water_recovery.fix(50)
    fs.Desal_2.desalter.recovery_cost.fix(0.01)
    fs.Desal_2.desalter.recovery_cost_offset.fix(35)
    fs.Desal_3.desalter.water_recovery.unfix()
    fs.Desal_3.desalter.brine_water_mass_percent.fix(80)
