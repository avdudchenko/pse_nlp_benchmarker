"""JSON problem configurations.

M1 supports the ``entry`` section only. That covers how to build a flowsheet and the
ordered list of steps that bring it to its initialized state. The square / optimize /
step sections arrive in M2 (PLAN.md section 3.1).

Steps are ordered and each has a ``kind``:

* ``setup``: structural. Every worker replays it, because IDAES creates some property
  components on first access, and some flowsheets add costing after initialization.
* ``initialize``: expensive value-only work. It runs once when the state cache is
  built, and the restored ModelState replaces it in workers.

Example::

    {
      "id": "watertap.ro_erd",
      "schema_version": 1,
      "package": "watertap",
      "entry": {
        "module": "watertap.flowsheets.RO_with_energy_recovery.RO_with_energy_recovery",
        "build": {"function": "build", "kwargs": {"erd_type": "pressure_exchanger"}},
        "steps": [
          {"function": "set_operating_conditions", "kind": "setup"},
          {"function": "initialize_system", "kind": "initialize"}
        ]
      }
    }

A ``function`` of the form ``"package.module:name"`` is imported from that module
instead of from ``entry.module``.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import time
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Callable

SCHEMA_VERSION = 1
STEP_KINDS = ("setup", "initialize")


def config_root() -> Path:
    return Path(str(resources.files("pse_nlp_benchmarker") / "problems" / "configs"))


class ConfigError(ValueError):
    """Raised for invalid problem configurations."""


@dataclass(frozen=True)
class Call:
    function: str
    kwargs: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Step(Call):
    kind: str = "setup"


@dataclass
class ProblemConfig:
    id: str
    package: str
    module: str
    build: Call
    steps: list[Step]
    description: str = ""
    tags: list[str] = field(default_factory=list)
    distribution: str | None = None
    source: str | None = None

    def package_version(self) -> str:
        """Installed version of the package that provides the flowsheet."""
        dist = self.distribution or self.package
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            return "unknown"

    def resolve(self, function: str) -> Callable:
        if ":" in function:
            mod_name, fn_name = function.split(":", 1)
        else:
            mod_name, fn_name = self.module, function
        mod = importlib.import_module(mod_name)
        try:
            return getattr(mod, fn_name)
        except AttributeError:
            raise ConfigError(f"{self.id}: {mod_name} has no function {fn_name!r}")


def _parse_call(obj: Any, where: str) -> Call:
    if isinstance(obj, str):
        return Call(obj)
    if isinstance(obj, dict) and isinstance(obj.get("function"), str):
        kwargs = obj.get("kwargs", {})
        if not isinstance(kwargs, dict):
            raise ConfigError(f"{where}: 'kwargs' must be an object")
        return Call(obj["function"], kwargs)
    raise ConfigError(f"{where}: expected a function name or {{'function': ..., 'kwargs': ...}}")


def parse_problem(data: dict, source: str | None = None) -> ProblemConfig:
    where = source or data.get("id", "<config>")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"{where}: schema_version must be {SCHEMA_VERSION}")
    for key in ("id", "package", "entry"):
        if key not in data:
            raise ConfigError(f"{where}: missing required key {key!r}")
    entry = data["entry"]
    if not isinstance(entry.get("module"), str):
        raise ConfigError(f"{where}: entry.module must be a string")
    build = _parse_call(entry.get("build", "build"), f"{where}: entry.build")
    steps = []
    for i, raw in enumerate(entry.get("steps", [])):
        call = _parse_call(raw, f"{where}: entry.steps[{i}]")
        kind = raw.get("kind", "setup") if isinstance(raw, dict) else "setup"
        if kind not in STEP_KINDS:
            raise ConfigError(f"{where}: entry.steps[{i}].kind must be one of {STEP_KINDS}")
        steps.append(Step(call.function, call.kwargs, kind))
    return ProblemConfig(
        id=data["id"],
        package=data["package"],
        module=entry["module"],
        build=build,
        steps=steps,
        description=data.get("description", ""),
        tags=list(data.get("tags", [])),
        distribution=data.get("distribution"),
        source=source,
    )


def _path_for_id(problem_id: str) -> Path:
    if "." not in problem_id:
        raise ConfigError(f"Problem id must look like '<package>.<name>', got {problem_id!r}")
    package, name = problem_id.split(".", 1)
    return config_root() / package / f"{name}.json"


def load_problem(id_or_path: str | Path) -> ProblemConfig:
    """Load a config by id (``watertap.ro_erd``) or by path to a JSON file."""
    p = Path(id_or_path)
    path = p if p.suffix == ".json" and p.exists() else _path_for_id(str(id_or_path))
    if not path.exists():
        raise ConfigError(f"No problem config found for {id_or_path!r} (looked at {path})")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cfg = parse_problem(data, source=str(path))
    if p.suffix != ".json" and cfg.id != str(id_or_path):
        raise ConfigError(f"{path}: id {cfg.id!r} does not match file location {id_or_path!r}")
    return cfg


def list_problems(include_test: bool = False) -> list[str]:
    ids = []
    for path in sorted(config_root().glob("*/*.json")):
        package = path.parent.name
        if package == "test" and not include_test:
            continue
        ids.append(f"{package}.{path.stem}")
    return ids


class BuildError(RuntimeError):
    """Raised when building a model or running one of its steps fails."""


def build_model(cfg: ProblemConfig, kinds=STEP_KINDS):
    """Build the flowsheet and run the steps whose kind is in ``kinds``, in order.

    Returns ``(model, timings)``, where ``timings`` maps the build and each step that
    ran to its duration in seconds.
    """
    timings: dict[str, float] = {}
    try:
        t = time.perf_counter()
        m = cfg.resolve(cfg.build.function)(**cfg.build.kwargs)
        timings["build"] = time.perf_counter() - t
    except Exception as err:
        raise BuildError(f"{cfg.id}: build '{cfg.build.function}' failed: {err!r}") from err
    for i, step in enumerate(cfg.steps):
        if step.kind not in kinds:
            continue
        try:
            t = time.perf_counter()
            cfg.resolve(step.function)(m, **step.kwargs)
            timings[f"{i}:{step.function}"] = time.perf_counter() - t
        except Exception as err:
            raise BuildError(
                f"{cfg.id}: step {i} '{step.function}' ({step.kind}) failed: {err!r}"
            ) from err
    return m, timings
