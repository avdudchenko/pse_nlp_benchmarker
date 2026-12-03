"""Hooks for watertap.bsm2_electronp (electroNP.BSM2_electroNP_no_bioP)."""

from __future__ import annotations


def deactivate_mixer_pressure_equalities(m):
    """Deactivate the redundant mixer pressure equalities, as in the BSM2 electroNP main().

    The mixers use ``MomentumMixingType.equality``; ``main()`` deactivates these
    pressure equalities before and after ``initialize_system`` (unit initialization
    re-activates them), otherwise the square problem is over-specified.
    """
    for mx in m.fs.mixers:
        mx.pressure_equality_constraints[0.0, 2].deactivate()
    m.fs.MX3.pressure_equality_constraints[0.0, 2].deactivate()
    m.fs.MX3.pressure_equality_constraints[0.0, 3].deactivate()
