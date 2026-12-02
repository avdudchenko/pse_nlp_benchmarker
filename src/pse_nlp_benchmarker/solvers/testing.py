"""Fake solvers used only by tests of the runner's failure handling."""

from __future__ import annotations

import os
import time

from .base import SolveOutcome, SolverAdapter


class CrashSolver(SolverAdapter):
    """Kills the worker process mid-solve, like a segfaulting solver."""

    id = "_test_crash"
    log_family = "none"
    description = "test only: hard-crashes the worker"

    def solve(self, model, log_path, time_limit_s):
        os._exit(3)


class HangSolver(SolverAdapter):
    """Never returns and ignores its time limit, like a stuck solver."""

    id = "_test_hang"
    log_family = "none"
    description = "test only: hangs until the runner kills it"

    def solve(self, model, log_path, time_limit_s):
        while True:
            time.sleep(60)


class NoopSolver(SolverAdapter):
    """Returns "optimal" without solving. Verification decides the real outcome."""

    id = "_test_noop"
    log_family = "none"
    description = "test only: reports optimal without solving"

    def solve(self, model, log_path, time_limit_s):
        return SolveOutcome(termination="optimal")


ADAPTERS = [CrashSolver(), HangSolver(), NoopSolver()]
