"""A two-bus example constructed entirely from analytic values."""

import numpy as np
from .dataset import build


def demo(include_tail=True):
    bus = np.zeros((2, 13))
    bus[:, :2] = [[1, 3], [2, 1]]
    gen = np.zeros((2, 10))
    gen[:, 0] = [1, 2]
    gen[:, 7:10] = [[1, 120, 10], [1, 40, 0]]
    branch = np.array([[1, 2, 0.01, 0.1, 0, 110, 0, 0, 0, 0, 1, -30, 30]], float)
    products = [
        dict(name=name, direction=d, minutes=m, fraction=f)
        for name, d, m, f in [
            ("up_5min", "up", 5, 0.02),
            ("up_20min", "up", 20, 0.05),
            ("down_5min", "down", 5, 0.02),
        ]
    ]
    case = dict(
        baseMVA=100.0,
        bus=bus,
        gen=gen,
        branch=branch,
        step_minutes=5,
        uc_available=np.ones(2, int),
        initial_commitment=np.ones(2, int),
        renewable_ids=[1],
        ramp_up_limit_mw=[10.0, 40.0],
        ramp_down_limit_mw=[10.0, 40.0],
        startup_ramp_mw=[10.0, 0.0],
        shutdown_ramp_mw=[10.0, 0.0],
        max_steps_to_close_gen=[4, 0],
        max_steps_to_recover_gen=[4, 0],
        startup_steps_per_gen=[2, 0],
        reserve_policy=dict(products=products),
    )
    t = np.arange(293)
    load = 80 + 5 * np.sin(2 * np.pi * t / 288)
    wind = 20 + 4 * np.cos(2 * np.pi * t / 288)
    r = np.zeros((len(t), 3, 2))
    r[:, :, 0] = load[:, None] * [0.02, 0.05, 0.02]
    window = dict(
        load_p=np.column_stack([0 * load, load]),
        load_q=np.zeros((len(t), 2)),
        renewable=wind[:, None],
        pg=np.column_stack([load - wind, wind]),
        commands=np.zeros((len(t), 2), int),
        commitment=np.ones((len(t), 2), int),
        reserve_delta=r,
    )
    return build(
        case, window, 0, 288, 4, include_tail, dict(case="synthetic_two_bus_v2")
    )
