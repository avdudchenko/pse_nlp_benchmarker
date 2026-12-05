"""JSON problem configurations.

A config defines:

* ``entry``: how to build the flowsheet, plus one ordered list of steps that bring it
  to its initialized state. Each step has a ``kind``:

  - ``setup``: structural. Every worker replays it, because IDAES creates some
    property components on first access, and some flowsheets add costing after
    initialization.
  - ``initialize``: expensive value-only work. It runs once when the state cache is
    built, and the restored ModelState replaces it in workers.

* ``params``: mutable Params created on a ``benchmark`` block attached to the model.
* ``square`` / ``optimize``: sections that turn the initialized model into the square
  problem and the optimization problem (fix/unfix, swap, constraints, objective,
  hooks).
* ``step``: per track, a target (a fixed variable or a config Param) and its small,
  medium and large values, from easy to hard.
* ``key_outputs``: numeric expressions recorded per case and compared with the
  ground truth.
* ``cold_start``: whether the problem has a ``cold`` track (default true whenever it
  has a square track): the square/base problem solved from an uninitialized point.
  Fixed values, params and active constraints come from the initialized state, as
  in square/base; every free variable is put back at the value the build and setup
  steps leave it, before any initialization.

Files are validated against ``configs/schema.json``, then checked semantically
(expression syntax, step definitions, hook references).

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
TRACKS = ("square", "optimize", "cold")
COLD = "cold"  # square/base problem, free variables at their pre-initialization values
STEP_SIZES = ("base", "small", "medium", "large")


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
    params: dict = field(default_factory=dict)
    square: dict = field(default_factory=dict)
    optimize: dict | None = None
    step: dict = field(default_factory=dict)  # track -> step definition
    key_outputs: dict = field(default_factory=dict)
    track_list: list | None = None  # config "tracks" (None: derived)
    cold_start: bool = True  # config "cold_start": add the cold track when there is a square track
    # The solver the flowsheet's own package solves it with.
    ground_truth: str = "ipopt-watertap"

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

    # -- which cases this problem defines
    def tracks(self) -> list[str]:
        """Tracks this problem defines: ``tracks`` from the config if given (e.g.
        ``["optimize"]`` for a flowsheet with no usable square problem), otherwise square
        plus optimize when there is an optimize section. ``cold`` follows the square
        track unless the config sets ``cold_start: false``."""
        if self.track_list is not None:
            out = [t for t in TRACKS if t in self.track_list and t != COLD]
        else:
            out = ["square"] + (["optimize"] if self.optimize is not None else [])
        if "square" in out and self.cold_start:
            out.append(COLD)
        return out

    def steps_for(self, track: str) -> list[str]:
        if track == COLD:
            return ["base"]
        return ["base"] + (["small", "medium", "large"] if track in self.step else [])

    def cases(self) -> list[tuple[str, str]]:
        return [(t, s) for t in self.tracks() for s in self.steps_for(t)]

    def needs_solved_state(self, track: str, step: str) -> bool:
        """Every case except square/base starts from the solved square point. A problem
        without a square track has no solved square point: its optimize cases start
        from the initialized state, as the flowsheet's own main() does."""
        if track == COLD or "square" not in self.tracks():
            return False
        return not (track == "square" and step == "base")

    def needs_initialized_state(self, track: str) -> bool:
        """Every track needs the cached initialized state: ``cold`` takes the
        square/base problem from it and resets only the free variables' values."""
        return True


def parse_call(obj: Any, where: str) -> Call:
    if isinstance(obj, str):
        return Call(obj)
    if isinstance(obj, dict) and isinstance(obj.get("function"), str):
        kwargs = obj.get("kwargs", {})
        if not isinstance(kwargs, dict):
            raise ConfigError(f"{where}: 'kwargs' must be an object")
        return Call(obj["function"], kwargs)
    raise ConfigError(f"{where}: expected a function name or {{'function': ..., 'kwargs': ...}}")


_SCHEMA = None


def config_schema() -> dict:
    global _SCHEMA
    if _SCHEMA is None:
        _SCHEMA = json.loads((config_root() / "schema.json").read_text(encoding="utf-8"))
    return _SCHEMA


def _schema_errors(data: dict) -> list[str]:
    import jsonschema

    validator = jsonschema.Draft202012Validator(config_schema())
    out = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path)):
        loc = "/".join(str(p) for p in err.absolute_path) or "<root>"
        out.append(f"{loc}: {err.message}")
    return out


def _check_section(section: dict, where: str, params: dict) -> None:
    from .expr import check_syntax

    for i, h in enumerate(section.get("hooks", [])):
        parse_call(h, f"{where}.hooks[{i}]")
    for name, text in section.get("constraints", {}).items():
        refs = check_syntax(text, kind="relational")
        _check_param_refs(refs, params, f"{where}.constraints.{name}")
    if "objective" in section:
        refs = check_syntax(section["objective"]["expr"], kind="numeric")
        _check_param_refs(refs, params, f"{where}.objective")


def _check_param_refs(refs, params, where):
    for r in refs:
        if "." not in r and "[" not in r and r not in params:
            raise ConfigError(f"{where}: {{{r}}} is not a component path or a config param")


def _semantic_checks(cfg: ProblemConfig, where: str) -> None:
    from .expr import check_syntax

    from pse_nlp_benchmarker.solvers import list_solvers

    if cfg.ground_truth not in list_solvers(include_test=True):
        raise ConfigError(f"{where}: ground_truth {cfg.ground_truth!r} is not a known solver config")
    if cfg.track_list is not None:
        if not cfg.track_list:
            raise ConfigError(f"{where}: tracks must not be empty")
        if "optimize" in cfg.track_list and cfg.optimize is None:
            raise ConfigError(f"{where}: tracks includes optimize but there is no optimize section")
        if "square" not in cfg.track_list and "square" in cfg.step:
            raise ConfigError(f"{where}: step.square given but the square track is disabled by tracks")

    _check_section(cfg.square, f"{where}: square", cfg.params)
    if cfg.optimize is not None:
        _check_section(cfg.optimize, f"{where}: optimize", cfg.params)
        if "objective" not in cfg.optimize and not cfg.optimize.get("hooks"):
            raise ConfigError(f"{where}: optimize needs an 'objective' (or a hook that adds one)")
    for track, sdef in cfg.step.items():
        if track == "optimize" and cfg.optimize is None:
            raise ConfigError(f"{where}: step.optimize given but there is no optimize section")
        target = sdef["target"]
        if "param" in target and target["param"] not in cfg.params:
            raise ConfigError(f"{where}: step.{track}.target param {target['param']!r} is not in params")
        if "apply" in sdef:
            _check_section(sdef["apply"], f"{where}: step.{track}.apply", cfg.params)
    for name, text in cfg.key_outputs.items():
        _check_param_refs(check_syntax(text, kind="numeric"), cfg.params, f"{where}: key_outputs.{name}")


def parse_problem(data: dict, source: str | None = None) -> ProblemConfig:
    where = source or data.get("id", "<config>")
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: config must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"{where}: schema_version must be {SCHEMA_VERSION}")
    for key in ("id", "package", "entry"):
        if key not in data:
            raise ConfigError(f"{where}: missing required key {key!r}")
    entry = data["entry"]
    if not isinstance(entry, dict) or not isinstance(entry.get("module"), str):
        raise ConfigError(f"{where}: entry.module must be a string")
    build = parse_call(entry.get("build", "build"), f"{where}: entry.build")
    steps = []
    for i, raw in enumerate(entry.get("steps", [])):
        call = parse_call(raw, f"{where}: entry.steps[{i}]")
        kind = raw.get("kind", "setup") if isinstance(raw, dict) else "setup"
        if kind not in STEP_KINDS:
            raise ConfigError(f"{where}: entry.steps[{i}].kind must be one of {STEP_KINDS}")
        steps.append(Step(call.function, call.kwargs, kind))
    errors = _schema_errors(data)
    if errors:
        raise ConfigError(f"{where}: invalid config:\n  " + "\n  ".join(errors))
    cfg = ProblemConfig(
        id=data["id"],
        package=data["package"],
        module=entry["module"],
        build=build,
        steps=steps,
        description=data.get("description", ""),
        tags=list(data.get("tags", [])),
        distribution=data.get("distribution"),
        source=source,
        params=dict(data.get("params", {})),
        square=dict(data.get("square", {})),
        optimize=dict(data["optimize"]) if "optimize" in data else None,
        step=dict(data.get("step", {})),
        key_outputs=dict(data.get("key_outputs", {})),
        track_list=list(data["tracks"]) if "tracks" in data else None,
        cold_start=bool(data.get("cold_start", True)),
        ground_truth=str(data.get("ground_truth", "ipopt-watertap")),
    )
    _semantic_checks(cfg, where)
    return cfg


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
