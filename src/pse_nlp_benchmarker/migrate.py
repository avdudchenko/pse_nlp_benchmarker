"""Upgrade older results files to the current results schema (docs/results-schema.md).

Every reader of stored runs (the report site, ``pse-bench changes``, the trends page)
loads results through ``migrate_results``, so a schema change never breaks the history
on the ``data`` branch.

Policy (frozen at v1.0):

* **Additive, optional fields** need no version bump. Readers must treat them as
  possibly missing (``dict.get``), because older runs don't have them. Examples so far:
  ``settings.ground_truth`` (M7), ``verification.max_scaled_residual`` (M6).
* **Anything else** (removing, renaming or retyping a field, a new required field, or a
  changed meaning) bumps ``schema_version`` in ``runner.RESULTS_SCHEMA_VERSION`` and the
  schema's ``const``, and adds a step here that upgrades version N-1 to N in place, plus
  a fixture test with a version N-1 file.
* ``schema/results.v1.frozen.json`` is the v1 surface (required fields and property
  names); ``test_migrate.py`` fails if v1's surface shrinks or its required set changes.
"""

from __future__ import annotations

CURRENT = 1

# version -> function upgrading a results dict from that version to version + 1
_STEPS: dict = {}


class SchemaVersionError(ValueError):
    """The results file is newer than this code, or has no upgrade path."""


def migrate_results(results: dict) -> dict:
    """Return ``results`` upgraded to schema ``CURRENT`` (in place; also returned)."""
    version = results.get("schema_version", 1)
    if not isinstance(version, int) or version < 1:
        raise SchemaVersionError(f"invalid schema_version {version!r}")
    if version > CURRENT:
        raise SchemaVersionError(f"results schema_version {version} is newer than this code ({CURRENT}); upgrade "
                                 "pse-nlp-benchmarker to read it")
    while version < CURRENT:
        step = _STEPS.get(version)
        if step is None:
            raise SchemaVersionError(f"no migration from schema_version {version}")
        step(results)
        version += 1
        results["schema_version"] = version
    return results
