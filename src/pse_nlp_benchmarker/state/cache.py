"""Initialized-state cache.

The initialized state is built once per problem by running every step, then
captured with ModelState. Each worker then rebuilds the model with only its ``setup``
steps and restores the state onto it.

Cache layout: ``<cache_dir>/<problem id>/<package>-<version>/initialized.json``.
The package version is part of the path, so a new flowsheet release never reuses a
stale state. The structure hash stored inside the state catches any other mismatch
when it is restored.

Command line (used by the runner, so the expensive build runs in its own process)::

    python -m pse_nlp_benchmarker.state.cache <problem id> <out path>
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

from pse_nlp_benchmarker.problems.config import ProblemConfig, build_model, load_problem
from pse_nlp_benchmarker.state.model_state import ModelState

DEFAULT_CACHE_DIR = "state_cache"


def default_cache_dir() -> Path:
    return Path(os.environ.get("PSE_BENCH_STATE_CACHE", DEFAULT_CACHE_DIR))


def state_path(cfg: ProblemConfig, cache_dir: str | os.PathLike | None = None) -> Path:
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    return cache_dir / cfg.id / f"{cfg.package}-{cfg.package_version()}" / "initialized.json"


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


def restore_model(cfg: ProblemConfig, path: str | os.PathLike):
    """Build the model with its setup steps only, then restore the cached state.

    Returns ``(model, timings)``. Raises ``BuildError`` if the build or a setup step
    fails, and ``StateMismatchError`` if the cached state doesn't fit the model.
    """
    t = time.perf_counter()
    m, timings = build_model(cfg, kinds=("setup",))
    state = ModelState.load(path)
    t_restore = time.perf_counter()
    state.restore(m)
    timings["restore"] = time.perf_counter() - t_restore
    timings["total"] = time.perf_counter() - t
    return m, timings


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the initialized-state cache for one problem.")
    parser.add_argument("problem", help="problem id, e.g. watertap.ro_erd")
    parser.add_argument("out", help="path of the state JSON to write")
    args = parser.parse_args(argv)
    cfg = load_problem(args.problem)
    state = build_state(cfg, args.out)
    meta = state.data["metadata"]
    print(f"[state] {cfg.id}: {len(state.data['vars'])} vars, built in {meta['total_time_s']:.1f} s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
