"""Hooks for config watertap.oaro (watertap.flowsheets.oaro.oaro)."""

from __future__ import annotations


def oaro_optimize_set_up(m):
    """``oaro.optimize_set_up`` at fixed system water recovery.

    The square section frees the P1 outlet pressure and fixes ``fs.water_recovery``
    (same solution as the flowsheet's simulation, but the step target is fixed).
    ``optimize_set_up`` asserts 2 DOF for the original specification (P1 fixed,
    recovery free), so swap back, call it, and fix the recovery again (1 DOF).
    """
    from watertap.flowsheets.oaro import oaro

    m.fs.P1.control_volume.properties_out[0].pressure.fix()
    m.fs.water_recovery.unfix()
    oaro.optimize_set_up(m)
    m.fs.water_recovery.fix()
