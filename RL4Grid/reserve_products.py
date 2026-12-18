"""Explicit nested reserve products with network deployment certificates.

Deployment scenarios scale positive bus demand proportionally. They test this
specified activation pattern, not every possible spatial error or N-k event.
"""

import numpy as np


def product_data(model, legacy):
    cfg = model.case["reserve_policy"]
    allowed = {"products", "renewable_downward_credit", "delivery_test"}
    if set(cfg) - allowed:
        raise ValueError("unknown multi-product reserve fields")
    if (
        cfg.get("delivery_test", "proportional_positive_load")
        != "proportional_positive_load"
    ):
        raise ValueError("unsupported reserve delivery scenario")
    result = []
    names = set()
    step = float(model.case.get("step_minutes") or 5.0)
    for p in cfg["products"]:
        if set(p) != {"name", "direction", "minutes", "fraction"}:
            raise ValueError("invalid reserve product fields")
        name = p["name"]
        minutes = float(p["minutes"])
        fraction = float(p["fraction"])
        if (
            not isinstance(name, str)
            or name in names
            or p["direction"] not in ("up", "down")
            or not np.isfinite([minutes, fraction]).all()
            or minutes <= 0
            or fraction < 0
        ):
            raise ValueError("invalid reserve product")
        names.add(name)
        ids = legacy["ids"].copy()
        if p["direction"] == "down" and cfg.get("renewable_downward_credit", True):
            ids = np.unique(np.r_[ids, model._renewable_local_ids()])
        key = "ramp_up_limit_mw" if p["direction"] == "up" else "ramp_down_limit_mw"
        full = np.asarray(
            model.case.get(key, np.full(len(model.case["gen"]), np.inf)), dtype=float
        )
        ramp = full[model.gen_ids[ids]] * minutes / step
        if p["direction"] == "down":
            ramp[np.isin(ids, model._renewable_local_ids())] = np.inf
        ramp = np.minimum(ramp, np.maximum(model.pmax[ids] - model.pmin[ids], 0.0))
        if np.any(np.isnan(ramp)) or np.any(ramp < 0):
            raise ValueError("invalid reserve ramp")
        result.append(
            dict(p, name=name, minutes=minutes, fraction=fraction, ids=ids, ramp=ramp)
        )
    if not result:
        raise ValueError("empty reserve product list")
    legacy.update(products=result, network_delivery=True)
    return legacy


def verify_products(model, loads, pg, commitment, data, certificate, tolerance):
    loads = np.atleast_2d(loads)
    pg = np.atleast_2d(pg)
    u = np.atleast_2d(commitment)
    rows = []
    available = np.maximum(
        model.case["uc_available"], model.case["initial_commitment"]
    )[model.gen_ids]
    if certificate is None or not all(
        k in certificate for k in ["reserve_delta", "reserve_theta"]
    ):
        raise ValueError("explicit reserve allocation and angles required")
    delta = np.asarray(certificate["reserve_delta"])
    theta = np.asarray(certificate["reserve_theta"])
    if delta.shape != (len(loads), len(data["products"]), model.ng) or theta.shape != (
        len(loads),
        len(data["products"]),
        model.nb,
    ):
        return dict(enabled=True, valid=False, reason="invalid_deployment_shape")
    largest = 0.0
    nested = 0.0
    for t in range(len(loads)):
        for j, p in enumerate(data["products"]):
            ids = p["ids"]
            up = p["direction"] == "up"
            sign = 1.0 if up else -1.0
            r = delta[t, j]
            allowed = np.zeros(model.ng, dtype=bool)
            allowed[ids] = True
            room = (model.pmax * u[t] - pg[t]) if up else (pg[t] - model.pmin * u[t])
            violation = max(
                float(np.max(-r, initial=0)),
                float(np.max(abs(r[~allowed]), initial=0)),
                float(
                    np.max(
                        r[ids] - np.minimum(room[ids], p["ramp"] * u[t, ids]), initial=0
                    )
                ),
            )
            stress = loads[t] + sign * p["fraction"] * np.maximum(loads[t], 0.0)
            check = model.verify(
                stress, theta[t, j], pg[t] + sign * r, u[t], availability=available
            )
            largest = max(largest, violation)
            for island in range(data["count"]):
                mask = data["generator_component"] == island
                demand = float(
                    np.maximum(
                        loads[t, model.bus_ids[data["component"] == island]], 0.0
                    ).sum()
                )
                required = p["fraction"] * demand
                delivered = float(r[mask].sum())
                rows.append(
                    dict(
                        step=t,
                        product=p["name"],
                        island=island,
                        positive_demand_mw=demand,
                        required_mw=required,
                        delivered_mw=delivered,
                        activation_balance_error_mw=abs(delivered - required),
                        capability_violation_mw=violation,
                        network=check,
                        valid=check["valid"]
                        and violation <= tolerance
                        and abs(delivered - required) <= tolerance,
                    )
                )
        ups = sorted(
            (j for j, p in enumerate(data["products"]) if p["direction"] == "up"),
            key=lambda j: data["products"][j]["minutes"],
        )
        for fast, slow in zip(ups, ups[1:]):
            nested = max(
                nested, float(np.max(delta[t, fast] - delta[t, slow], initial=0))
            )
    return dict(
        enabled=True,
        valid=all(x["valid"] for x in rows) and nested <= tolerance,
        policy=model.case["reserve_policy"],
        delivery_test="proportional_positive_load",
        maximum_capability_violation_mw=max(largest, 0.0),
        maximum_nested_violation_mw=max(nested, 0.0),
        rows=rows,
    )
