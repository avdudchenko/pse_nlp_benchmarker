"""Hooks for WaterTAP flowsheets: one module per flowsheet, named after its config.

Config ``watertap.<name>`` keeps its hooks in ``hooks/watertap/<name>.py`` and refers
to them as ``"pse_nlp_benchmarker.problems.hooks.watertap.<name>:<function>"``.
Helpers shared by several flowsheets live in ``common.py``.
"""

# Older configs refer to "pse_nlp_benchmarker.problems.hooks.watertap:initialize_flowsheet_costing".
from .common import initialize_flowsheet_costing  # noqa: F401
