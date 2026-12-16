"""Pounce adapters: ``pounce_v2``, ``pounce_v2_presolve``,
``pounce_v2_wtscale``.

* **Interface.** These use ``pyomo-pounce``'s v2 interface (``pyomo_pounce.v2.Pounce``,
  a subclass of Pyomo's own ``Ipopt`` v2 class), so the NL writer, ``writer_config``
  (presolve, ``scale_model``), option passing and ``.sol`` loading are the same as
  ``ipopt_v2``.
* **Defaults.** Taken from ``ipopt_v2.v2_defaults``, with ``linear_solver=feral``.
  Retries are on: the benchmark tests Pounce with its internal retries enabled. The
  four retries named in ``ipopt_v2.POUNCE_RETRY_OPTIONS`` are set to ``yes``
  explicitly. In Pounce 0.19 every other whole-solve retry also defaults to ``yes``
  (e.g. ``infeasibility_presolve_retry``, ``infeasibility_saddle_escape_retry``,
  ``feral_infeasibility_scaling_retry``); ``l1_fallback_on_restoration_failure``
  defaults to ``no``.
* **Log.** Pounce ignores ``output_file``, so its stdout is captured (``tee``) into
  the case's ``solver.log``. The worker parses it with the Ipopt-family parser,
  which counts one ``Number of Iterations`` block per attempt.
* **JSON report.** ``--json-output`` is a command-line flag, not a ``key=value``
  option. ``_ReportingPounce`` appends it to the options Pyomo passes on the command
  line (``Ipopt._process_options``). The report gives the linear solver used, the
  final attempt's iteration count, wall time, and one record per retry that fired
  (``statistics.<retry option>`` with base/retry status, iterations, and whether the
  retry was promoted). If a future Pyomo stops calling ``_process_options``, the
  report is missing and retries are still counted from the log.
"""

from __future__ import annotations

import contextlib
import json
import traceback
from pathlib import Path

from .base import SolveOutcome, SolverAdapter
from .ipopt_v2 import v2_defaults, watertap_jacobian_scaling

REPORT_FILE = "solver_report.json"


def _reporting_pounce_class():
    from pyomo_pounce.v2 import Pounce

    class _ReportingPounce(Pounce):
        """Pounce v2 that also writes the JSON solve report."""

        report_path: str | None = None

        def _process_options(self, opt_file, options):
            args = list(super()._process_options(opt_file, options))
            if self.report_path:
                args += ["--json-output", self.report_path]
            return args

    return _ReportingPounce


def parse_pounce_report(path) -> dict | None:
    """Summarize a ``pounce.solve-report/v1`` JSON file (None if missing/unreadable)."""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    stats = d.get("statistics", {})
    retries = []
    for name, rec in stats.items():
        if isinstance(rec, dict) and ("promoted" in rec or "retry_status" in rec):
            retries.append(
                {
                    "strategy": name,
                    "promoted": rec.get("promoted"),
                    "base_status": rec.get("base_status"),
                    "base_iterations": rec.get("base_iteration_count"),
                    "retry_status": rec.get("retry_status"),
                    "retry_iterations": rec.get("retry_iteration_count"),
                    "detail": {k: v for k, v in rec.items() if not isinstance(v, (list, dict))},
                }
            )
    if stats.get("dual_divergence_retry_promoted"):
        retries.append({"strategy": "dual_divergence_retry", "promoted": True})
    # after a local-infeasibility verdict Pounce re-solves through a "second opinion"
    # ladder (scaling, mu strategy, perturbed start, presolve, ...), recorded apart from
    # ``statistics``: one record per rung tried, after the base solve
    so = d.get("second_opinion") or {}
    rung_iters = so.get("rung_iteration_counts") or []
    for i, rung in enumerate(so.get("tried") or []):
        retries.append({"strategy": f"second_opinion:{rung}", "promoted": None,
                        "base_status": so.get("base_status"), "base_iterations": so.get("base_iteration_count"),
                        "retry_status": None, "retry_iterations": rung_iters[i] if i < len(rung_iters) else None,
                        "detail": {}})
    return {
        "schema": d.get("schema"),
        "status": (d.get("solution") or {}).get("status"),
        "iteration_count_final_attempt": stats.get("iteration_count"),
        "wall_time_s": stats.get("total_wallclock_time_secs"),
        "restoration_calls": stats.get("restoration_calls"),
        "linear_solver": (d.get("linear_solver") or {}).get("solver_name"),
        "retries": retries,
        # whole run (base + every rung) when the ladder ran; the log misses rungs that
        # print no iteration block (square_system_lm)
        "total_iterations": so.get("total_iteration_count"),
        "total_wall_time_s": so.get("total_wallclock_secs"),
        "solver": (d.get("fair_metadata") or {}).get("solver"),
    }


@contextlib.contextmanager
def _space_free_name(model):
    """Give the model a name without spaces during the solve.

    Pyomo's v2 Ipopt interface names its temporary files after the model
    (``to_legal_filename(model.name)`` keeps spaces), and Pounce 0.20 splits the
    ``option_file_name=<path>`` it receives at spaces ("Read Option: "Cycle". It is not
    a valid option"), so it fails on any model named like IDAES's "Steam Cycle Model"
    (found 2026-12-04, M10). Ipopt reads the same path fine. Only the label changes;
    component names don't include the top-level model's name.
    """
    old = getattr(model, "_name", None)
    if old is None or " " not in str(old):
        yield
        return
    model._name = str(old).replace(" ", "_")
    try:
        yield
    finally:
        model._name = old


class PounceV2(SolverAdapter):
    """``pounce`` through pyomo-pounce's v2 interface, for one (presolve, scaling) combination."""

    log_family = "ipopt"  # Pounce's log follows Ipopt's format (see ipopt_log.py)

    def __init__(self, id: str, presolve: bool, scaling: str, description: str, options: dict | None = None):
        self.id = id
        self.presolve = presolve
        self.scaling = scaling
        self.description = description
        self.options = dict(options or {})  # extra solver options (options variants, tests)

    def with_options(self, id, options, description):
        return PounceV2(id, presolve=self.presolve, scaling=self.scaling, description=description,
                        options={**self.options, **options})

    def available(self) -> bool:
        try:
            import pyomo_pounce  # noqa: F401
            from pyomo_pounce.v2 import Pounce
        except ImportError:
            return False
        return bool(Pounce().available())

    def solve(self, model, log_path, time_limit_s):
        options = {**self.options, "print_user_options": "yes", "max_wall_time": float(time_limit_s)}
        writer_config = {"linear_presolve": self.presolve}
        out = SolveOutcome(time_limit_option="max_wall_time", scaling_mode=self.scaling)
        report_path = str(Path(log_path).with_name(REPORT_FILE))
        Path(report_path).unlink(missing_ok=True)
        try:
            v2_defaults("pounce", options, writer_config, self.scaling)
            out.requested_options = dict(options)
            out.writer_config = dict(writer_config)
            solver = _reporting_pounce_class()()
            solver.report_path = report_path
            scaling_ctx = (
                watertap_jacobian_scaling(
                    model,
                    max_grad=options.get("nlp_scaling_max_gradient", 100),
                    min_scale=options.get("nlp_scaling_min_value", 1e-8),
                )
                if self.scaling == "user-jacobian"
                else contextlib.nullcontext()
            )
            with open(log_path, "w", encoding="utf-8", errors="replace") as log, scaling_ctx, _space_free_name(model):
                results = solver.solve(
                    model,
                    tee=[log],
                    solver_options=options,
                    writer_config=writer_config,
                    load_solutions=False,
                    raise_exception_on_nonoptimal_result=False,
                )
            out.termination = str(results.termination_condition)
            # load whatever point the solver returned, so verification measures it
            try:
                results.solution_loader.load_vars()
            except Exception:
                pass
        except Exception:
            out.exception = traceback.format_exc()
        out.report = parse_pounce_report(report_path)
        if out.report is not None:
            out.report["path"] = REPORT_FILE
        return out


ADAPTERS = [
    PounceV2("pounce_v2", presolve=False, scaling="gradient-based",
             description="pounce (pyomo-pounce v2), gradient-based scaling, presolve off, retries on"),
    PounceV2("pounce_v2_presolve", presolve=True, scaling="gradient-based",
             description="pounce (pyomo-pounce v2), gradient-based scaling, linear presolve on, retries on"),
    PounceV2("pounce_v2_wtscale", presolve=False, scaling="user-jacobian",
             description="pounce (pyomo-pounce v2), WaterTAP Jacobian scaling, presolve off, retries on"),
]
