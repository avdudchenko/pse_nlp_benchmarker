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


#: Looser constraint-violation tolerance for the one retry of a failed unit initialization.
RETRY_CONSTR_VIOL_TOL = 1e-6


def initialize_system(m, **kwargs):
    """Upstream ``initialize_system`` (sequential decomposition, ipopt-watertap), with
    one retry for a unit whose initialization fails.

    On Linux (Ipopt 3.13.2 / MA27 from idaes-ext, ubuntu 24.04), mixer ``MX2``'s
    initialization stalls at an unscaled constraint violation of 1.49e-8: round-off on
    a large term, just above ipopt-watertap's ``constr_viol_tol`` of 1e-8. Ipopt then
    stops with "Search Direction is becoming Too Small", which Pyomo reports as an
    error. On Windows the same solve converges. A failed unit is re-initialized
    once, still with ipopt-watertap, with ``constr_viol_tol`` = 1e-6. The full
    flowsheet solves afterwards use the solver defaults, so this only affects the
    starting point.
    """
    import logging

    from idaes.core.base.unit_model import UnitModelBlockData
    from watertap.flowsheets.electroNP import BSM2_electroNP_no_bioP as fs_module

    log = logging.getLogger(__name__)
    orig = UnitModelBlockData.initialize
    retried = []

    def initialize_with_retry(self, *args, **kw):
        try:
            return orig(self, *args, **kw)
        except Exception as err:
            log.warning("%s initialization failed (%r); retrying once with constr_viol_tol=%g",
                        self.name, err, RETRY_CONSTR_VIOL_TOL)
            retried.append(self.name)
            kw["optarg"] = {**(kw.get("optarg") or {}), "constr_viol_tol": RETRY_CONSTR_VIOL_TOL}
            return orig(self, *args, **kw)

    UnitModelBlockData.initialize = initialize_with_retry
    try:
        fs_module.initialize_system(m, **kwargs)
    finally:
        UnitModelBlockData.initialize = orig
    if retried:
        print(f"initialize_system: retried {', '.join(retried)} with constr_viol_tol={RETRY_CONSTR_VIOL_TOL:g}")
