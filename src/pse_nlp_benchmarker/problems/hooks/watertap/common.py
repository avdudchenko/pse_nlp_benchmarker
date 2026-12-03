"""Hooks shared by several WaterTAP flowsheets.

Hooks absorb API differences between WaterTAP releases. The benchmark always runs
against the latest release, but the configs should also keep working on the release a
developer has installed locally.
"""

from __future__ import annotations

# costing blocks found on WaterTAP flowsheets, in initialization order
_COSTING_BLOCKS = ("zo_costing", "ro_costing", "costing")


def initialize_flowsheet_costing(m):
    """Initialize every flowsheet-level costing block that exists.

    seawater_RO_desalination changed between releases:

    - watertap 1.5 has separate ``fs.zo_costing`` and ``fs.ro_costing`` blocks,
      initialized by its ``initialize_costing(m)``;
    - watertap 1.8 has one ``fs.costing`` block and no ``initialize_costing``
      (``main()`` calls ``m.fs.costing.initialize()`` directly).
    """
    found = [name for name in _COSTING_BLOCKS if hasattr(m.fs, name)]
    if not found:
        raise RuntimeError("no flowsheet costing block found (looked for fs." + ", fs.".join(_COSTING_BLOCKS) + ")")
    for name in found:
        getattr(m.fs, name).initialize()
