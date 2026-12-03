"""Hooks for watertap.mvc (mvc.mvc_single_stage)."""

from __future__ import annotations


def touch_separator_properties(m):
    """Build the on-demand properties that ``initialize_system`` touches.

    ``initialize_system`` touches ``mass_frac_phase_comp`` on the feed separator's
    mixed and outlet states, which adds variables and constraints during
    initialization. Touching them in a setup step keeps the structure identical
    between the captured state and every worker.
    """
    sep = m.fs.separator_feed
    for sb in (sep.mixed_state, sep.hx_brine_cold_state, sep.hx_distillate_cold_state):
        sb[0].mass_frac_phase_comp["Liq", "TDS"]
