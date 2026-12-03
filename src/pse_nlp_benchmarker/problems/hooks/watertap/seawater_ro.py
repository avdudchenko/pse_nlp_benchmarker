"""Hooks for config watertap.seawater_ro
(watertap.flowsheets.seawater_RO_desalination.seawater_RO_desalination)."""

from __future__ import annotations


def relax_tss_lower_bounds(m):
    """Remove the zero lower bounds on the free TSS state variables.

    The RO membrane passes almost no TSS (B_comp = 1e-10 m/s), so every TSS flow,
    mass fraction and concentration from the RO permeate onward sits at about 1e-9,
    on top of its zero lower bound. With the ground truth's bound_relax_factor = 0,
    Ipopt then fails on any square solve that moves the recovery by more than about
    1% (tested 2026-12-02: 0.4245 -> 0.43 infeasible; with these bounds removed,
    0.43 / 0.45 / 0.50 solve). Name-based, so the same variables are relaxed in
    every case regardless of the current values.
    """
    from pyomo.environ import Var

    for v in m.component_data_objects(Var, descend_into=True):
        if not v.fixed and "tss" in v.name:
            v.setlb(None)
