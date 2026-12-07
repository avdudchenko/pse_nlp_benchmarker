"""State cache: initialized and solved states, built once per problem.

Two stages, each a ModelState JSON:

* ``initialized``: build, then every step in order. Square/base cases start here.
* ``solved``: the initialized state with the config's ``square`` section applied,
  solved once with the ground truth (``ipopt-watertap``) and verified. Optimize and
  step cases start here, following the flowsheets' own init → solve → optimize order.
  If the ground truth can't solve the base square problem, the solved state is not
  written, and those cases are reported as ``state_failed``.

Cache layout: ``<cache_dir>/<problem id>/<package>-<version>/<stage>-<fingerprint>.json``.
The package version is part of the path, so a new flowsheet release never reuses a
stale state. The fingerprint covers the config, the benchmark's own hook code and the
Pyomo / IDAES versions (see :func:`state_fingerprint`). The structure hash stored
inside the state catches any other mismatch when it is restored.

Command line (used by the runner, so each expensive build runs in its own process)::

    python -m pse_nlp_benchmarker.state.cache <problem id> <out path>
    python -m pse_nlp_benchmarker.state.cache <problem id> <out path> --stage solved \\
        --initialized <path> --time-limit 900 --log <solver log path>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

from pse_nlp_benchmarker.problems.config import ProblemConfig, build_model, load_problem
from pse_nlp_benchmarker.state.model_state import ModelState

DEFAULT_CACHE_DIR = "state_cache"
STAGES = ("initialized", "solved")
GROUND_TRUTH = "ipopt-watertap"


def default_cache_dir() -> Path:
    return Path(os.environ.get("PSE_BENCH_STATE_CACHE", DEFAULT_CACHE_DIR))


def _base_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for dist in ("pyomo", "idaes-pse"):
        try:
            out[dist] = version(dist)
        except PackageNotFoundError:
            out[dist] = None
    return out


def _hooks_digest(cfg: ProblemConfig) -> str | None:
    """Hash of every hook source file, if the config's entry uses the benchmark's hooks.
    Hooks import shared helpers (``hda_common``, ...), so the whole package is hashed:
    editing any hook rebuilds the states of the problems that use hooks."""
    calls = [cfg.module] + [c.function for c in [cfg.build, *cfg.steps]]
    if not any(c and c.startswith("pse_nlp_benchmarker.") for c in calls):
        return None
    root = Path(__file__).resolve().parents[1] / "problems" / "hooks"
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))  # same hash on Windows checkouts
    return h.hexdigest()[:12]


def state_fingerprint(cfg: ProblemConfig, stage: str) -> str:
    """Hash of the config content a cached state depends on.

    * initialized: the entry module, build call and entry steps; the source of the
      benchmark's hook modules, when the config uses any; and the Pyomo and
      idaes-pse versions (every flowsheet is built on them, while the cache
      directory is keyed on the flowsheet package's version only).
    * solved: those, plus the ``square`` section and ``params``.

    Editing any of these invalidates the cache automatically. Other parts of a
    config (the ``step`` section, optimize, key outputs) don't affect cached states.
    """
    content = {
        "module": cfg.module,
        "build": [cfg.build.function, cfg.build.kwargs],
        "steps": [[s.function, s.kwargs, s.kind] for s in cfg.steps],
        "versions": _base_versions(),
    }
    hooks = _hooks_digest(cfg)
    if hooks:
        content["hooks"] = hooks
    if stage == "solved":
        content.update(square=cfg.square, params=cfg.params)
        if cfg.ground_truth != GROUND_TRUTH:  # the solved state is the ground truth's solution
            content["ground_truth"] = cfg.ground_truth
    blob = json.dumps(content, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def state_path(cfg: ProblemConfig, cache_dir: str | os.PathLike | None = None, stage: str = "initialized") -> Path:
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    return (cache_dir / cfg.id / f"{cfg.package}-{cfg.package_version()}"
            / f"{stage}-{state_fingerprint(cfg, stage)}.json")


def build_state(cfg: ProblemConfig, path: str | os.PathLike) -> ModelState:
    """Build + run every step, capture the state, and save it to ``path``."""
    t = time.perf_counter()
    m, timings = build_model(cfg)
    state = ModelState.capture(
        m,
        label=cfg.id,
        metadata={
            "stage": "initialized",
            "package": cfg.package,
            "package_version": cfg.package_version(),
            "step_timings_s": timings,
            "total_time_s": time.perf_counter() - t,
            "python": platform.python_version(),
        },
    )
    state.save(path)
    return state


def restore_model(cfg: ProblemConfig, path: str | os.PathLike, before_restore=None):
    """Build the model with its setup steps only, then restore the cached state.

    ``before_restore(m)`` runs between the setup steps and the restore. It is used to
    apply the ``square`` section before restoring a solved state, which was captured
    with that section applied.

    Returns ``(model, timings)``. Raises ``BuildError`` if the build or a setup step
    fails, and ``StateMismatchError`` if the cached state doesn't fit the model.
    """
    t = time.perf_counter()
    m, timings = build_model(cfg, kinds=("setup",))
    if before_restore is not None:
        before_restore(m)
    state = ModelState.load(path)
    t_restore = time.perf_counter()
    state.restore(m)
    timings["restore"] = time.perf_counter() - t_restore
    timings["total"] = time.perf_counter() - t
    return m, timings


class GroundTruthError(RuntimeError):
    """The ground truth could not solve the base square problem."""


def build_solved_state(cfg: ProblemConfig, initialized_path, path, time_limit_s: float = 900.0,
                       log_path=None, residual_tol: float = 1e-6, residual_abs_floor: float = 1e-8, residual_abs_tol: float = 1e-10) -> ModelState:
    """Initialized state + square section, solved and verified with the problem's ground truth."""
    from pse_nlp_benchmarker.metrics import verify_solution
    from pse_nlp_benchmarker.problems.apply import apply_section, check_square, ensure_benchmark_block
    from pse_nlp_benchmarker.solvers import get_adapter
    from pse_nlp_benchmarker.solvers.ipopt_log import read_ipopt_log

    t = time.perf_counter()
    m, _ = restore_model(cfg, initialized_path)
    ensure_benchmark_block(m, cfg)
    apply_section(m, cfg, cfg.square, "square")
    check_square(m)
    log_path = str(log_path or Path(path).with_suffix(".log"))
    gt = cfg.ground_truth
    outcome = get_adapter(gt).solve(m, log_path, time_limit_s)
    log = read_ipopt_log(log_path)
    ver = verify_solution(m, tol=residual_tol, abs_floor=residual_abs_floor, abs_tol=residual_abs_tol)
    if outcome.exception or log.status not in ("optimal", "acceptable") or not ver["passed"]:
        raise GroundTruthError(
            f"{cfg.id}: {gt} did not solve the base square problem "
            f"(status={log.status}, verified={ver['passed']}, worst={ver.get('worst_constraint')})"
            + (f"\n{outcome.exception}" if outcome.exception else "")
        )
    state = ModelState.capture(
        m,
        label=cfg.id,
        metadata={
            "stage": "solved",
            "solver": gt,
            "iterations": log.iterations,
            "package": cfg.package,
            "package_version": cfg.package_version(),
            "total_time_s": time.perf_counter() - t,
            "python": platform.python_version(),
        },
    )
    state.save(path)
    return state


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build a cached state for one problem.")
    parser.add_argument("problem", help="problem id, e.g. watertap.ro_erd")
    parser.add_argument("out", help="path of the state JSON to write")
    parser.add_argument("--stage", choices=STAGES, default="initialized")
    parser.add_argument("--initialized", help="initialized state to start from (stage solved)")
    parser.add_argument("--time-limit", type=float, default=900.0)
    parser.add_argument("--log", help="solver log path (stage solved)")
    parser.add_argument("--residual-tol", type=float, default=1e-6)
    parser.add_argument("--residual-abs-floor", type=float, default=1e-8)
    parser.add_argument("--residual-abs-tol", type=float, default=1e-10)
    args = parser.parse_args(argv)
    cfg = load_problem(args.problem)
    if args.stage == "initialized":
        state = build_state(cfg, args.out)
    else:
        if not args.initialized:
            parser.error("--initialized is required for --stage solved")
        state = build_solved_state(cfg, args.initialized, args.out, args.time_limit, args.log, args.residual_tol,
                                   args.residual_abs_floor, args.residual_abs_tol)
    meta = state.data["metadata"]
    print(f"[state:{args.stage}] {cfg.id}: {len(state.data['vars'])} vars, built in {meta['total_time_s']:.1f} s -> {args.out}")
    return 0


if __name__ == "__main__":  # required on Windows: Pyomo spawns helper processes
    sys.exit(main())
