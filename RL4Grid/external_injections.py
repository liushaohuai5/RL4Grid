"""Verify dispatch with fixed negative active demand."""

import numpy as np
from .verification_policy import POWER_TOLERANCE_MW, INTEGER_TOLERANCE
from .reserve_constraints import verify_reserves

POLICY = {"mode": "fixed_negative_pd"}


def effective_load(model, load, reduction, tolerance=POWER_TOLERANCE_MW):
    load = np.asarray(load, dtype=float)
    reduction = np.asarray(reduction, dtype=float)
    if load.shape != (len(model.case["bus"]),) or reduction.shape != (model.nb,):
        raise ValueError("original bus-row load and local bus-row reduction required")
    limit = np.maximum(-load[model.bus_ids], 0.0)
    if not np.isfinite(load).all() or not np.isfinite(reduction).all():
        raise ValueError("nonfinite external dispatch")
    positive = limit == 0.0
    if np.any(abs(reduction[positive]) > 1e-9):
        raise ValueError("external dispatch cannot change nonnegative demand")
    if np.any(reduction < -tolerance) or np.any(reduction > limit + tolerance):
        raise ValueError("external dispatch exceeds original-injection-to-zero bounds")
    result = load.copy()
    result[model.bus_ids] += reduction
    return result


def verify_external_witness(model, load, renewable, witness):
    """Independently verify bounded injection and every original constraint."""
    reduction = np.asarray(
        witness.get("negative_pd_adjustment", np.zeros(model.nb)), dtype=float
    )
    if np.any(reduction != 0):
        return dict(valid=False, reason="external injection is fixed")
    try:
        actual = effective_load(model, load, reduction)
    except ValueError as error:
        return {"valid": False, "reason": str(error)}
    available = np.maximum(
        model.case["initial_commitment"], model.case["uc_available"]
    )[model.gen_ids]
    checks = model.verify(
        actual,
        witness["theta"],
        witness["pg"],
        witness["commitment"],
        mw_tol=POWER_TOLERANCE_MW,
        availability=available,
    )
    reserves = verify_reserves(
        model,
        actual,
        witness["pg"],
        witness["commitment"],
        tolerance=POWER_TOLERANCE_MW,
        certificate=witness,
    )
    required = (
        np.asarray(model.case.get("must_run", np.zeros(len(model.case["gen"]))))[
            model.gen_ids
        ]
        * model.eligible
    )
    must_run_error = float(
        np.max(required - np.asarray(witness["commitment"]), initial=0.0)
    )
    vre_error = float(
        np.max(witness["pg"][model._renewable_local_ids()] - renewable, initial=0.0)
    )
    limit = np.maximum(-np.asarray(load)[model.bus_ids], 0.0)
    bound_error = max(
        float(np.max(-reduction, initial=0.0)),
        float(np.max(reduction - limit, initial=0.0)),
    )
    return {
        "valid": checks["valid"]
        and reserves["valid"]
        and vre_error <= POWER_TOLERANCE_MW
        and bound_error <= POWER_TOLERANCE_MW
        and must_run_error <= INTEGER_TOLERANCE,
        "checks": checks,
        "reserve_checks": reserves,
        "renewable_violation_mw": vre_error,
        "must_run_commitment_violation": must_run_error,
        "external_bound_violation_mw": bound_error,
        "external_reference_mw": float(limit.sum()),
        "external_reduction_mw": float(reduction.sum()),
        "external_remaining_mw": float((limit - reduction).sum()),
        "activation_external_dispatch_held_fixed": True,
        "policy": POLICY,
    }
