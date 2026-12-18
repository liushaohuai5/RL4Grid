"""Explicit joint baseline/activation witnesses through 5/20 minute deadlines.

Each origin is a separate counterfactual, not an accumulation of simultaneous
errors. Upward delivery interpolates the nested 5 and 20 minute allocations;
downward delivery is tested after one step. This certifies the declared ramp
to the response deadline, not the unspecified duration/recovery of an event.
"""

import numpy as np


def pending_paths(history, index, products):
    """history entries contain index, positive_load, reserve_delta (3,ng)."""
    up = sorted(
        (j for j, p in enumerate(products) if p["direction"] == "up"),
        key=lambda j: products[j]["minutes"],
    )
    down = [j for j, p in enumerate(products) if p["direction"] == "down"]
    if (
        len(up) != 2
        or len(down) != 1
        or [products[j]["minutes"] for j in up] != [5.0, 20.0]
        or products[down[0]]["minutes"] != 5.0
    ):
        raise ValueError(
            "reserve path policy requires 5/20 minute up and 5 minute down"
        )
    fast, slow = up
    result = []

    def upward(entry, age):
        if age == 0:
            return (
                np.zeros(entry["reserve_delta"].shape[1]),
                0.0 * entry["positive_load"],
            )
        a = (4 - age) / 3.0
        b = (age - 1) / 3.0
        delta = a * entry["reserve_delta"][fast] + b * entry["reserve_delta"][slow]
        fraction = a * products[fast]["fraction"] + b * products[slow]["fraction"]
        return delta, fraction * entry["positive_load"]

    for entry in history:
        age = int(index - entry["index"])
        if 1 <= age <= 4:
            delta, load = upward(entry, age)
            prev, _ = upward(entry, age - 1)
            result.append(
                dict(
                    origin=entry["index"],
                    direction="up",
                    age=age,
                    delta=delta,
                    previous_delta=prev,
                    load_delta=load,
                )
            )
        if age == 1:
            j = down[0]
            delta = -entry["reserve_delta"][j]
            result.append(
                dict(
                    origin=entry["index"],
                    direction="down",
                    age=age,
                    delta=delta,
                    previous_delta=np.zeros_like(delta),
                    load_delta=-products[j]["fraction"] * entry["positive_load"],
                )
            )
    return result
