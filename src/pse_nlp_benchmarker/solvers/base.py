"""Solver adapter interface."""

from __future__ import annotations

import abc
import functools
import re
import subprocess
from dataclasses import dataclass, field


@dataclass
class SolveOutcome:
    """What an adapter reports about one solve. The worker adds parsed log data."""

    termination: str | None = None  # Pyomo termination condition, as a string
    exception: str | None = None  # traceback text if the solve raised
    requested_options: dict = field(default_factory=dict)  # options the adapter passed
    writer_config: dict | None = None  # NL writer config (v2 routes)
    scaling_mode: str | None = None
    time_limit_option: str | None = None  # e.g. "max_cpu_time"
    report: dict | None = None  # solver-specific machine-readable data (e.g. Pounce's JSON report summary)


class SolverAdapter(abc.ABC):
    """One benchmark solver configuration (one row of the solver matrix)."""

    #: config id, e.g. "ipopt_v2_presolve"
    id: str = ""
    #: log format the worker parses ("ipopt", or "none" for test solvers)
    log_family: str = "ipopt"
    #: one-line description for listings
    description: str = ""
    #: for an option variant (``base+tag``, see ``sweeps``): what it is and changes; None otherwise
    variant: dict | None = None

    def with_options(self, id: str, options: dict, description: str) -> "SolverAdapter":
        """A copy of this config with extra solver options (an option variant). Only
        configs that take solver options support it."""
        raise NotImplementedError(f"{self.id} does not support option variants")

    @abc.abstractmethod
    def solve(self, model, log_path: str, time_limit_s: float) -> SolveOutcome:
        """Solve ``model`` in place, writing the solver log to ``log_path``."""

    def available(self) -> bool:
        return True


# --------------------------------------------------------------------- Ipopt helpers
INSTRUMENTATION_OPTIONS = frozenset(
    {"output_file", "print_user_options", "max_cpu_time", "max_wall_time", "file_print_level", "option_file_name"}
)
"""Options the benchmark adds for logging and time limits. They are excluded from
the options check."""


@functools.lru_cache(maxsize=None)
def ipopt_version(executable: str = "ipopt") -> tuple[int, int, int] | None:
    """Version of the ``ipopt`` executable that Pyomo will run, or None."""
    from pyomo.common import Executable

    path = Executable(executable).path()
    if not path:
        return None
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"Ipopt\s+(\d+)\.(\d+)\.(\d+)", out)
    return tuple(int(g) for g in m.groups()) if m else None


def ipopt_time_limit_option() -> str:
    """``max_wall_time`` exists from Ipopt 3.14; older builds only have ``max_cpu_time``."""
    v = ipopt_version()
    return "max_wall_time" if v is not None and v >= (3, 14, 0) else "max_cpu_time"


def ipopt_instrumentation(log_path: str, time_limit_s: float) -> tuple[dict, str]:
    """Options that make Ipopt log everything the worker parses, plus the time limit."""
    opt = ipopt_time_limit_option()
    return (
        {
            "output_file": log_path,
            "print_user_options": "yes",
            opt: float(time_limit_s),
        },
        opt,
    )
