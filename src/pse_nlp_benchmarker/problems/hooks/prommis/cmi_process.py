"""Hooks for prommis.cmi_process (examples.cmi_process_flowsheet)."""

from __future__ import annotations


def transform_enthalpy_scaling(m):
    """Apply main()'s enthalpy-equation scaling factors as constraint transforms.

    ``set_scaling`` gives the five reactor/mixer enthalpy equations a scaling factor
    of 1e-6 (suffix). Their terms are of order 1e7-1e8 W, so after convergence their
    unscaled residuals sit at the round-off floor, 1e-8 to 4e-8 W, which is above
    ipopt-watertap's absolute ``constr_viol_tol`` of 1e-8. Whether the ground truth
    then reports "Optimal" or "Restoration Failed" depended on floating-point noise
    (it changed with module import order; tested 2026-12-03). Multiplying those
    constraints by their own scaling factor (and removing the suffix entry, so the
    factor isn't applied twice) puts the residual floor near 1e-14 without changing
    the solution set.
    """
    import pyomo.environ as pyo
    import idaes.core.util.scaling as iscale

    for c in m.component_data_objects(pyo.Constraint, active=True, descend_into=True):
        if "enthalpy" not in c.parent_component().local_name:
            continue
        sf = iscale.get_scaling_factor(c)
        if sf is None:
            continue
        iscale.constraint_scaling_transform(c, sf)
        iscale.unset_scaling_factor(c)
