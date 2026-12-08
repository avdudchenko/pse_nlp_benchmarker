"""Static explanations for the "How it works" and "Solvers" pages (report/build.py).

The numbers on those pages (limits, tolerances, options, versions) come from the run's
own results.json; only the prose lives here.
"""

from __future__ import annotations

# family id -> (interface, what it is, what it tests). Keyed like data.FAMILIES.
FAMILY_NOTES: dict[str, tuple[str, str, str]] = {
    "ipopt-watertap": (
        "Legacy Pyomo <code>ipopt</code> interface, through WaterTAP's <code>get_solver()</code>, unmodified",
        "Ipopt as WaterTAP users run it. WaterTAP's solver wrapper uses user scaling: the model's "
        "IDAES scaling factors, plus a Jacobian-based scaling factor for every constraint that has none, "
        "computed at the starting point.",
        "The default ground truth: the solver WaterTAP flowsheets are written for. A problem's base cases "
        "must be solved by it directly.",
    ),
    "ipopt-idaes": (
        "Legacy Pyomo <code>ipopt</code> interface, through IDAES <code>get_solver()</code>, unmodified",
        "Ipopt as IDAES ships it: IDAES's configured defaults (gradient-based scaling, <code>tol=1e-6</code>, "
        "<code>max_iter=200</code>) and Ipopt's own defaults for everything else, including "
        "<code>constr_viol_tol=1e-4</code> and MA27. Its options are not aligned with the other configs on "
        "purpose. Drawn in the ipopt-watertap color with a star marker and a dashed line.",
        "The ground truth for the IDAES flowsheets, which are solved with it upstream. On the other problems "
        "it shows how IDAES's out-of-the-box settings compare with WaterTAP's and the tuned configs.",
    ),
    "ipopt_v2": (
        "Pyomo's <code>ipopt_v2</code> interface via IDAES <code>get_solver(\"ipopt_v2\")</code> (NL writer v2)",
        "The same Ipopt executable, driven through the newer interface. The NL writer applies the model's "
        "scaling factors (<code>scale_model</code>) and can eliminate linear equality constraints "
        "(<code>linear_presolve</code>) before Ipopt sees the problem. Ipopt then adds its own "
        "gradient-based scaling.",
        "Whether the v2 interface, presolve and gradient-based scaling solve more than the legacy setup. "
        "<code>ipopt_v2_presolve</code> is the ground truth for PrOMMiS flowsheets that are solved that "
        "way upstream.",
    ),
    "ipopt_v2_ma57": (
        "As Ipopt v2, with <code>linear_solver=ma57</code>",
        "Ipopt v2 with the HSL MA57 sparse symmetric indefinite solver, shipped in the IDAES Ipopt build.",
        "How much the linear solver changes robustness and effort, everything else equal.",
    ),
    "ipopt_v2_ma97": (
        "As Ipopt v2, with <code>linear_solver=ma97</code>",
        "Ipopt v2 with HSL MA97 (multifrontal, parallel-capable), shipped in the IDAES Ipopt build.",
        "How much the linear solver changes robustness and effort, everything else equal.",
    ),
    "ipopt_v2_mumps": (
        "As Ipopt v2, with <code>linear_solver=mumps</code>",
        "Ipopt v2 with MUMPS, the open-source multifrontal solver shipped in the IDAES Ipopt build.",
        "Whether an open-source linear solver can replace HSL on these flowsheets.",
    ),
    "pounce_v2": (
        "<code>pyomo-pounce</code> v2 interface (a subclass of Pyomo's Ipopt v2 class)",
        "<a href=\"https://github.com/jkitchin/pounce\">Pounce</a>, an interior-point solver derived from "
        "Ipopt, with its <a href=\"https://github.com/jkitchin/feral\">FERAL</a> linear solver. Its internal "
        "retries are on: when a solve fails, it re-solves with a different barrier strategy, a perturbed "
        "start or other recovery steps, and returns the best attempt.",
        "Whether Pounce's built-in robustness features solve cases Ipopt fails. The Pounce retries page "
        "shows which retries fired.",
    ),
    "uno_ipopt": (
        "<code>unopy</code> (Uno's Python bindings) on the same .nl file, evaluated through PyNumero's AmplNLP",
        "Uno, a unified nonlinear optimization framework, with its Ipopt-like preset: a primal-dual "
        "interior-point method with a filter line search. Linear algebra is the MUMPS solver bundled in the "
        "wheel. It uses its own gradient-based function scaling.",
        "Whether an independent implementation of Ipopt's algorithm gets the same results on the identical problem.",
    ),
    "uno_filtersqp": (
        "<code>unopy</code> on the same .nl file, evaluated through PyNumero's AmplNLP",
        "Uno with its filterSQP-like preset: a trust-region sequential quadratic programming method with a "
        "filter, solving QP subproblems with BQPD. Unlike the other solvers here, it is an active-set method, "
        "not an interior-point one.",
        "Whether an SQP method behaves differently on these flowsheets, especially from a nearby solution "
        "(the step cases).",
    ),
}

VARIANT_NOTES = {
    "main": ("<code>&lt;family&gt;</code>",
             "The family's default: the model's scaling factors applied by the NL writer, the solver's own "
             "gradient-based scaling on top, linear presolve off."),
    "presolve": ("<code>&lt;family&gt;_presolve</code>",
                 "As the default, with the NL writer's linear presolve on: linear equality constraints that "
                 "fix or define a variable are eliminated before the solve, and the variables are restored "
                 "afterwards."),
    "wtscale": ("<code>&lt;family&gt;_wtscale</code>",
                "WaterTAP's scaling instead of gradient-based scaling: every constraint without a scaling "
                "factor gets ipopt-watertap's Jacobian-based factor, computed on the full model. Presolve "
                "off, because the factors fit only the full model. This separates the effect of the solver "
                "from the effect of scaling."),
}

OPTION_NOTES = {
    "tol": "convergence tolerance on the scaled optimality error",
    "constr_viol_tol": "absolute tolerance on the unscaled constraint violation",
    "acceptable_constr_viol_tol": "same, for an 'acceptable' termination",
    "bound_relax_factor": "0: bounds are not relaxed, so a solution satisfies them exactly",
    "honor_original_bounds": "no: no projection back onto the original bounds",
    "max_iter": "iteration limit (high on purpose: the time limit normally stops a run)",
    "linear_solver": "sparse linear solver for the KKT system",
    "nlp_scaling_method": "gradient-based: the solver scales; user-scaling: the model's factors",
    "mu_strategy_fallback": "Pounce retry: re-solve with another barrier-parameter strategy",
    "infeasibility_mu_strategy_retry": "Pounce retry after converging to an infeasible point",
    "infeasibility_perturbed_start_retry": "Pounce retry from a perturbed starting point",
    "dual_divergence_retry": "Pounce retry when the dual variables diverge",
    "preset": "Uno's method preset",
    "primal_tolerance": "Uno's feasibility tolerance",
    "dual_tolerance": "Uno's stationarity tolerance",
    "max_iterations": "iteration limit",
    "use_function_scaling": "Uno's gradient-based function scaling",
    "function_scaling_threshold": "largest gradient after scaling (as Ipopt's nlp_scaling_max_gradient)",
    "function_scaling_lower_bound": "smallest scaling factor (as Ipopt's nlp_scaling_min_value)",
    "logger": "log level",
}

WRITER_NOTES = {
    "scale_model": "the NL writer applies the model's scaling_factor suffixes",
    "linear_presolve": "the NL writer eliminates linear equality constraints",
    "skip_trivial_constraints": "constraints with no variables are not written",
}
