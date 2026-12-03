"""Hooks shared by the WaterTAP nf_dspmde configs (watertap.nf, watertap.nf_with_bypass)."""

from __future__ import annotations


def nf_touch_feed_properties(m):
    """Build the on-demand feed properties that ``nf.initialize`` creates.

    ``set_NF_feed`` calls ``assert_electroneutrality``, which touches the feed's
    ``conc_mol_phase_comp``. That adds variables and constraints during
    initialization, so the structure would differ on restore. Touching it here in a
    setup step builds the same components before the state is captured and in every
    worker.
    """
    m.fs.feed.properties[0].conc_mol_phase_comp[...]
