"""Hooks for config idaes.subcritical_boiler
(idaes.models_extra.power_generation.flowsheets.subcritical_power_plant.subcritical_boiler)."""

from __future__ import annotations

import os
import tempfile


def build():
    """The model ``main(m=None)`` creates before it calls ``create_model``.

    A steady-state flowsheet with the IAPWS-95 water and ideal flue-gas property
    packages, exactly as in ``main``. ``create_model``, ``set_inputs`` and
    ``initialize`` then run as the config's entry steps.
    """
    import pyomo.environ as pyo
    from idaes.core import FlowsheetBlock
    from idaes.models.properties import iapws95
    from idaes.models_extra.power_generation.properties.flue_gas_ideal import FlueGasParameterBlock

    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.prop_water = iapws95.Iapws95ParameterBlock()
    m.fs.prop_gas = FlueGasParameterBlock()
    return m


def initialize(m):
    """Upstream ``initialize(m)``, run from scratch in an empty temporary directory.

    ``initialize`` loads ``subcritical_boiler_init.json.gz`` from the current directory
    if it exists (and skips the initialization), and otherwise initializes and then
    writes that file there. Running it in a fresh directory makes it always take the
    from-scratch path and keeps the file out of the working tree; the upstream test
    does the same with ``run_module_in_tmp_path``.
    """
    from idaes.models_extra.power_generation.flowsheets.subcritical_power_plant import (
        subcritical_boiler,
    )

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            subcritical_boiler.initialize(m)
        finally:
            os.chdir(cwd)
