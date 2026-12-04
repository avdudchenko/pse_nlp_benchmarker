"""Capture the run environment: versions of everything that can change results."""

from __future__ import annotations

import datetime as _dt
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

TRACKED_DISTRIBUTIONS = (
    "pse-nlp-benchmarker",
    "pyomo",
    "idaes-pse",
    "idaes-examples",
    "watertap",
    "watertap-solvers",
    "prommis",
    "pounce-solver",
    "pyomo-pounce",
    "unopy",
    "numpy",
    "scipy",
)


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_sha() -> str | None:
    here = Path(__file__).resolve().parent
    try:
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        if out.returncode != 0 or not sha:
            return None
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        return sha + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def _executable_info(name: str) -> dict | None:
    from pyomo.common import Executable

    path = Executable(name).path()
    if not path:
        return None
    info = {"path": path}
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30)
        info["version_output"] = (out.stdout or out.stderr).strip().splitlines()[0] if (out.stdout or out.stderr) else None
    except (OSError, subprocess.SubprocessError) as err:
        info["version_output"] = f"error: {err!r}"
    return info


def _pounce_info() -> dict | None:
    """The Pounce binary pyomo-pounce will run (bundled vs PATH), if installed."""
    try:
        import pyomo_pounce
    except ImportError:
        return None
    try:
        info = pyomo_pounce.check_binary()
    except Exception as err:  # pragma: no cover
        return {"error": repr(err)}
    return {k: info.get(k) for k in ("resolved_executable", "resolved_build_id", "using_bundled", "shadowing_path_binaries")}


def os_name(system: str | None = None) -> str:
    """``linux`` / ``macos`` / ``windows`` (else the lower-cased ``platform.system()``)."""
    system = (system if system is not None else platform.system()).lower()
    return {"darwin": "macos"}.get(system, system)


OS_ORDER = ("linux", "macos", "windows")  # Linux first: the neutral default on the site
OS_LABELS = {"linux": "Linux", "macos": "macOS", "windows": "Windows"}


def run_os(results: dict) -> str | None:
    """The OS a run (or shard) ran on: ``environment.os``, else parsed from
    ``environment.platform`` (runs before M11 don't record it)."""
    env = results.get("environment") or {}
    if env.get("os"):
        return env["os"]
    plat = (env.get("platform") or "").split("-", 1)[0]
    return os_name(plat) if plat else None


def capture_environment() -> dict:
    return {
        "os": os_name(),  # each OS is a separate run (PLAN.md M11); added after v1.0, optional
        "captured_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "git_sha": _git_sha(),
        "packages": {d: _version(d) for d in TRACKED_DISTRIBUTIONS},
        "executables": {"ipopt": _executable_info("ipopt"), "pounce": _pounce_info()},
    }
