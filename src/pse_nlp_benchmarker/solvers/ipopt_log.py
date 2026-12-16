"""Parse Ipopt-family solver logs (Ipopt and Pounce).

For Ipopt, the log is Ipopt's ``output_file`` written with ``print_user_options=yes``.
For Pounce, it is the captured stdout; Pounce doesn't write ``output_file``. Either
way, the log is the one source of iteration counts, timings, effective options, and
exit status that works the same way for the legacy and the v2 Pyomo interfaces.

Formats handled:

* Banner. Ipopt prints ``This is Ipopt version 3.13.2, running with linear solver
  ma27.``. Pounce prints ``This is POUNCE version 0.19.0, running with linear solver
  FERAL.``.
* User options. Ipopt prints rows as ``name = value  yes``; Pounce prints them as
  ``name value (used)``.
* Attempts. A Pounce solve that retries internally prints one statistics block,
  with its own ``Number of Iterations....:`` line, per attempt, followed by a single
  final ``EXIT:``. ``iterations_per_attempt`` lists them, and ``iterations`` is the
  total.
* Starting point. The first iteration-0 row (``0  objective  inf_pr  inf_du ...``) is
  the point the solver actually starts from, after its bound push. ``initial_inf_pr``
  and ``initial_inf_du`` come from it (the first attempt's, for Pounce). On a solve that
  starts from a converged point, a large ``initial_inf_pr`` means the push moved it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# "This is Ipopt version 3.13.2, running with linear solver ma27."
# "This is Ipopt version 3.14.17, running with linear solver MUMPS 5.7.3."
# "This is POUNCE version 0.19.0, running with linear solver FERAL."
_BANNER = re.compile(r"This is (Ipopt|POUNCE) version ([\w.]+), running with linear solver ([A-Za-z0-9_]+)")
_ITERS = re.compile(r"Number of Iterations\.+:\s*(\d+)")
_ITER_ROW = re.compile(r"^\s*(\d+)r?\s+[-+]?\d\.\d+e[-+]\d+\s+\d\.\d+e[-+]\d+", re.M)
# "   0  0.0000000e+00 1.00e+05 1.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0"
_ITER0_ROW = re.compile(r"^\s*0\s+([-+]?\d\.\d+e[-+]\d+)\s+(\d\.\d+e[-+]\d+)\s+(\d\.\d+e[-+]\d+)\s", re.M)
_EXIT = re.compile(r"^EXIT:\s*(.+?)\s*$", re.M)
_OPT_ROW_IPOPT = re.compile(r"^\s*(\S+)\s+=\s+(.+?)\s+(yes|no)\s*$")
_OPT_ROW_POUNCE = re.compile(r"^\s*([a-z][a-z0-9_]*)\s+(.+?)\s+\((used|notused|not used|unused)\)\s*$")
# Ipopt 3.13: "Total CPU secs in IPOPT (w/o function evaluations)   =      0.001"
# Ipopt 3.14: "Total seconds in IPOPT (w/o function evaluations)    =      0.001"
#             "Total seconds in IPOPT                               = 0.123"
# Pounce:     "Total seconds in POUNCE                              = 0.015"
_T_NOFUNC = re.compile(r"Total (?:CPU secs|seconds) in IPOPT \(w/o function evaluations\)\s*=\s*([\d.eE+-]+)")
_T_FUNC = re.compile(r"Total (?:CPU secs|seconds) in NLP function evaluations\s*=\s*([\d.eE+-]+)")
_T_TOTAL = re.compile(r"Total seconds in (?:IPOPT|POUNCE)\s*=\s*([\d.eE+-]+)")

# EXIT message prefix -> benchmark status
_EXIT_STATUS = [
    ("Optimal Solution Found", "optimal"),
    ("Solved To Acceptable Level", "acceptable"),
    ("Converged to a point of local infeasibility", "infeasible"),
    ("Problem has inconsistent variable bounds", "infeasible"),
    ("Problem has too few degrees of freedom", "infeasible"),
    ("Not Enough Degrees of Freedom", "infeasible"),  # Pounce's wording of the line above
    ("Problem has only fixed variables and constraints are infeasible", "infeasible"),
    ("Presolve detected the feasible region is empty", "infeasible"),  # Pounce
    # a square problem has no objective to optimize: a feasible point is its solution
    ("Feasible point for square problem found", "optimal"),
    ("Feasible Point Found", "optimal"),  # Pounce
    ("Maximum Number of Iterations Exceeded", "max_iter"),
    ("Maximum CPU time exceeded", "time_limit"),
    ("Maximum wallclock time exceeded", "time_limit"),
    ("Maximum Wall Time Exceeded", "time_limit"),
    ("Restoration Failed", "restoration_failed"),
]


def exit_status(message: str | None) -> str | None:
    if not message:
        return None
    low = message.lower()
    for prefix, status in _EXIT_STATUS:
        if low.startswith(prefix.lower()):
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
    solver: str | None = None  # "Ipopt" or "POUNCE"
    version: str | None = None
    linear_solver: str | None = None
    user_options: dict = field(default_factory=dict)  # name -> value (as the solver reports it)
    unused_options: list = field(default_factory=list)  # set by the user but not used in this solve
    iterations: int | None = None  # total over all attempts
    iterations_per_attempt: list = field(default_factory=list)
    exit_message: str | None = None
    status: str | None = None
    time_ipopt_s: float | None = None  # w/o function evaluations (or total, if not split)
    time_func_s: float | None = None
    initial_objective: float | None = None  # first iteration-0 row: the start after the bound push
    initial_inf_pr: float | None = None
    initial_inf_du: float | None = None
    found: bool = False

    @property
    def solver_time_s(self) -> float | None:
        if self.time_ipopt_s is None and self.time_func_s is None:
            return None
        return (self.time_ipopt_s or 0.0) + (self.time_func_s or 0.0)

    @property
    def attempts(self) -> int:
        return max(1, len(self.iterations_per_attempt)) if self.found else 0


def _user_options(lines: list[str]) -> tuple[dict, list]:
    out, unused = {}, []
    for i, line in enumerate(lines):
        if not line.strip().startswith("List of user-set options"):
            continue
        started = False
        for row in lines[i + 1 :]:
            s = row.strip()
            if s.startswith("*") or s.startswith("This is") or s.startswith("Number of"):
                break
            if not s:
                if started:
                    break
                continue
            m = _OPT_ROW_IPOPT.match(row) or _OPT_ROW_POUNCE.match(row)
            if m and m.group(1) != "Name":
                out[m.group(1)] = _num(m.group(2))
                if m.group(3) in ("no", "notused", "not used", "unused"):
                    unused.append(m.group(1))
                started = True
        break
    return out, unused


def parse_ipopt_log(text: str) -> IpoptLog:
    log = IpoptLog(found=bool(text))
    m = _BANNER.search(text)
    if m:
        log.solver, log.version, log.linear_solver = m.group(1), m.group(2), m.group(3)
    log.user_options, log.unused_options = _user_options(text.splitlines())
    m0 = _ITER0_ROW.search(text)
    if m0:
        log.initial_objective, log.initial_inf_pr, log.initial_inf_du = (float(g) for g in m0.groups())
    per_attempt = [int(x) for x in _ITERS.findall(text)]
    if per_attempt:
        log.iterations_per_attempt = per_attempt
        log.iterations = sum(per_attempt)
    else:  # aborted run: fall back to the last iteration row printed
        rows = [int(r) for r in _ITER_ROW.findall(text)]
        log.iterations = max(rows) if rows else None
        log.iterations_per_attempt = [log.iterations] if log.iterations is not None else []
    exits = _EXIT.findall(text)
    if exits:
        log.exit_message = exits[-1]
        log.status = exit_status(log.exit_message)
    nofunc = [float(x) for x in _T_NOFUNC.findall(text)]
    func = [float(x) for x in _T_FUNC.findall(text)]
    if nofunc or func:
        log.time_ipopt_s = sum(nofunc) if nofunc else None
        log.time_func_s = sum(func) if func else None
    else:
        total = [float(x) for x in _T_TOTAL.findall(text)]
        if total:
            log.time_ipopt_s = sum(total)
    return log


def read_ipopt_log(path) -> IpoptLog:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return parse_ipopt_log(f.read())
    except FileNotFoundError:
        return IpoptLog()
