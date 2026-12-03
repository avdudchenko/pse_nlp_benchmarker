"""Hooks for config prommis.diafiltration (prommis.nanofiltration.diafiltration)."""

from __future__ import annotations


def optimize_set_up(m):
    """``main()``'s optimization set-up, with the recovery bounds as config Params.

    ``main()`` calls ``add_product_constraints(m, Li_recovery_bound=0.95,
    Co_recovery_bound=0.635)``, ``add_objective`` (total annualized cost) and
    ``set_scaling`` after ``unfix_opt_variables``. The bounds here are the mutable
    Params ``benchmark.Li_recovery_bound`` / ``benchmark.Co_recovery_bound`` so the
    step can move them. The config's ``unfix`` then adds bounds to the stage lengths
    (upstream leaves them unbounded).
    """
    from prommis.nanofiltration import diafiltration as d

    d.unfix_opt_variables(m)  # as main(), before set_scaling's Jacobian autoscaling
    d.add_product_constraints(
        m,
        Li_recovery_bound=m.benchmark.Li_recovery_bound,
        Co_recovery_bound=m.benchmark.Co_recovery_bound,
    )
    d.add_objective(m)
    d.set_scaling(m)
