"""Hooks for config prommis.diafiltration_two_salt
(prommis.nanofiltration.diafiltration_flowsheet_two_salt).

The flowsheet's ``main()`` builds the model inline (there is no ``build`` function)
and then plots. These hooks split it into the benchmark's entry steps, in main()'s
order: build + ``fix_variables`` -> membrane initialization -> ``add_and_connect_streams``.
"""

from __future__ import annotations

# main()'s feed specification
CATIONS = ["Li", "Co"]
ANIONS = ["Cl"]
INLET_FLOW_VOLUME = {"feed": 12.5, "diafiltrate": 3.75}
INLET_CONCENTRATION = {
    "feed": {"Li": 245, "Co": 288, "Cl": 821},
    "diafiltrate": {"Li": 14, "Co": 3, "Cl": 20},
}


def build():
    """main() up to (not including) the membrane initialization."""
    from idaes.core import FlowsheetBlock
    from idaes.models.unit_models import Feed, Product
    from pyomo.environ import ConcreteModel

    from prommis.nanofiltration import diafiltration_flowsheet_two_salt as fsmod
    from prommis.nanofiltration.multi_component_diafiltration import MultiComponentDiafiltration
    from prommis.nanofiltration.multi_component_diafiltration_solute_properties import (
        MultiComponentDiafiltrationSoluteParameter,
    )
    from prommis.nanofiltration.multi_component_diafiltration_stream_properties import (
        MultiComponentDiafiltrationStreamParameter,
    )

    m = ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.stream_properties = MultiComponentDiafiltrationStreamParameter(cation_list=CATIONS, anion_list=ANIONS)
    m.fs.properties = MultiComponentDiafiltrationSoluteParameter(cation_list=CATIONS, anion_list=ANIONS)
    m.fs.feed_block = Feed(property_package=m.fs.stream_properties)
    m.fs.diafiltrate_block = Feed(property_package=m.fs.stream_properties)
    m.fs.membrane = MultiComponentDiafiltration(
        property_package=m.fs.properties,
        cation_list=CATIONS,
        anion_list=ANIONS,
        include_boundary_layer=True,
        NFE_module_length=10,
        NFE_boundary_layer_thickness=5,
        NFE_membrane_thickness=5,
    )
    fsmod.update_membrane_parameters(m)
    m.fs.retentate_block = Product(property_package=m.fs.stream_properties)
    m.fs.permeate_block = Product(property_package=m.fs.stream_properties)
    fsmod.fix_variables(m, INLET_FLOW_VOLUME, INLET_CONCENTRATION)
    return m


def initialize_membrane(m):
    """main(): ``m.fs.membrane.default_initializer().initialize(m.fs.membrane)``."""
    m.fs.membrane.default_initializer().initialize(m.fs.membrane)
