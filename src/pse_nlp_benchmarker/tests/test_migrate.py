"""Results schema v1 freeze and the migration hook (docs/results-schema.md)."""

import json
from importlib import resources

import pytest

from pse_nlp_benchmarker.migrate import CURRENT, SchemaVersionError, migrate_results
from pse_nlp_benchmarker.runner import RESULTS_SCHEMA_VERSION


def _schema(name):
    return json.loads((resources.files("pse_nlp_benchmarker") / "schema" / name).read_text(encoding="utf-8"))


@pytest.mark.unit
def test_v1_surface_is_frozen():
    """v1 may only grow by optional fields: no property disappears, the required sets
    don't change. A breaking change needs a schema_version bump and a migration step."""
    s, frozen = _schema("results.schema.json"), _schema("results.v1.frozen.json")
    assert s["properties"]["schema_version"] == {"const": 1} and RESULTS_SCHEMA_VERSION == CURRENT == 1
    parts = {"top": s, "settings": s["properties"]["settings"], "case": s["$defs"]["case"]}
    for name, part in parts.items():
        assert part.get("required", []) == frozen[name]["required"], f"{name}: required fields changed"
        missing = set(frozen[name]["properties"]) - set(part.get("properties", {}))
        assert not missing, f"{name}: v1 properties removed: {sorted(missing)}"


@pytest.mark.unit
def test_migrate_results():
    old = {"run_id": "x", "cases": []}           # pre-versioned files count as v1
    assert migrate_results(old) is old
    assert migrate_results({"schema_version": 1})["schema_version"] == 1
    with pytest.raises(SchemaVersionError, match="newer than this code"):
        migrate_results({"schema_version": CURRENT + 1})
    with pytest.raises(SchemaVersionError, match="invalid"):
        migrate_results({"schema_version": 0})
