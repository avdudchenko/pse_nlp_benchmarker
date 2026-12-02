"""Parse Ipopt output files (``output_file`` with ``print_user_options=yes``).

The log is the one source of iteration counts, timings, effective options, and exit
status that works the same way for the legacy and the v2 Pyomo interfaces.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# "This is Ipopt version 3.13.2, running with linear solver ma27."
# "This is Ipopt version 3.14.17, running with linear solver MUMPS 5.7.3."
_BANNER = re.compile(r"This is Ipopt version ([\w.]+), running with linear solver ([A-Za-z0-9_]+)")
_ITERS = re.compile(r"Number of Iterations\.+:\s*(\d+)")
_ITER_ROW = re.compile(r"^\s*(\d+)r?\s+[-+]?\d\.\d+e[-+]\d+\s+\d\.\d+e[-+]\d+", re.M)
_EXIT = re.compile(r"^EXIT:\s*(.+?)\s*$", re.M)
_OPT_ROW = re.compile(r"^\s*(\S+)\s+=\s+(.+?)\s+(yes|no)\s*$")
# Ipopt 3.13: "Total CPU secs in IPOPT (w/o function evaluations)   =      0.001"
# Ipopt 3.14: "Total seconds in IPOPT (w/o function evaluations)    =      0.001"
#             "Total seconds in IPOPT                               = 0.123"
_T_NOFUNC = re.compile(r"Total (?:CPU secs|seconds) in IPOPT \(w/o function evaluations\)\s*=\s*([\d.eE+-]+)")
_T_FUNC = re.compile(r"Total (?:CPU secs|seconds) in NLP function evaluations\s*=\s*([\d.eE+-]+)")
_T_TOTAL = re.compile(r"Total seconds in IPOPT\s*=\s*([\d.eE+-]+)")

# EXIT message prefix -> benchmark status
_EXIT_STATUS = [
    ("Optimal Solution Found", "optimal"),
    ("Solved To Acceptable Level", "acceptable"),
    ("Converged to a point of local infeasibility", "infeasible"),
    ("Problem has inconsistent variable bounds", "infeasible"),
    ("Problem has too few degrees of freedom", "infeasible"),
    ("Maximum Number of Iterations Exceeded", "max_iter"),
    ("Maximum CPU time exceeded", "time_limit"),
    ("Maximum wallclock time exceeded", "time_limit"),
    ("Restoration Failed", "restoration_failed"),
]


def exit_status(message: str | None) -> str | None:
    if not message:
        return None
    for prefix, status in _EXIT_STATUS:
        if message.startswith(prefix):
            return status
    return "solver_error"  # e.g. "Invalid number in NLP function...", "Search Direction..."


def _num(s: str):
    try:
        f = float(s)
    except ValueError:
        return s
    return int(f) if f.is_integer() and re.fullmatch(r"[-+]?\d+", s) else f


@dataclass
class IpoptLog:
    version: str | None = None
    linear_solver: str | None = None
    user_options: dict = field(default_factory=dict)  # name -> value (as Ipopt reports it)
    iterations: int | None = None
    exit_message: str | None = None
    status: str | None = None
    time_ipopt_s: float | None = None  # w/o function evaluations
    time_func_s: float | None = None
    found: bool = False

    @property
    def solver_time_s(self) -> float | None:
        if self.time_ipopt_s is None and self.time_func_s is None:
            return None
        return (self.time_ipopt_s or 0.0) + (self.time_func_s or 0.0)


def parse_ipopt_log(text: str) -> IpoptLog:
    log = IpoptLog(found=bool(text))
    m = _BANNER.search(text)
    if m:
        log.version, log.linear_solver = m.group(1), m.group(2)
    # user-set options table
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("List of user-set options"):
            for row in lines[i + 1 :]:
                if row.startswith("*") or row.startswith("This is Ipopt"):
                    break
                om = _OPT_ROW.match(row)
                if om and om.group(1) != "Name":
                    log.user_options[om.group(1)] = _num(om.group(2))
            break
    m = _ITERS.search(text)
    if m:
        log.iterations = int(m.group(1))
    else:  # aborted run: fall back to the last iteration row printed
        rows = [int(r) for r in _ITER_ROW.findall(text)]
        log.iterations = max(rows) if rows else None
    exits = _EXIT.findall(text)
    if exits:
        log.exit_message = exits[-1]
        log.status = exit_status(log.exit_message)
    m = _T_NOFUNC.search(text)
    if m:
        log.time_ipopt_s = float(m.group(1))
    m = _T_FUNC.search(text)
    if m:
        log.time_func_s = float(m.group(1))
    if log.time_ipopt_s is None and log.time_func_s is None:
        m = _T_TOTAL.search(text)
        if m:
            log.time_ipopt_s = float(m.group(1))
    return log


def read_ipopt_log(path) -> IpoptLog:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return parse_ipopt_log(f.read())
    except FileNotFoundError:
        return IpoptLog()
