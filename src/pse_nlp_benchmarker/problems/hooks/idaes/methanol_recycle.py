"""Hooks for config idaes.methanol_recycle
(idaes_examples.notebooks.docs.flowsheets.methanol_flowsheet_w_recycle).

main(m) runs build_model, set_inputs, scale_flowsheet, initialize_flowsheet, a solve,
add_costing and a second solve; the config calls the module functions directly. Only the
model creation and main()'s first solve need hooks.
"""

from __future__ import annotations

from .methanol import solve_ground_truth

__all__ = ["build", "solve_ground_truth"]


def build():
    """main()'s caller: ``m = ConcreteModel(); build_model(m)``."""
    from idaes_examples.notebooks.docs.flowsheets.methanol_flowsheet_w_recycle import build_model
    from pyomo.environ import ConcreteModel

    m = ConcreteModel()
    build_model(m)
    return m
