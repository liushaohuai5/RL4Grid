"""Content-verified numeric datasets. No executable inputs or path lookups in metadata."""

import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np

from .certified_env import CertifiedDCPEnvironment
from .network import DCPNetwork


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(root, name, digest=None):
    path = (root / name).resolve()
    if root not in path.parents:
        raise ValueError("dataset path escapes its root")
    raw = path.read_bytes()
    if digest is not None and _digest(raw) != digest:
        raise ValueError(f"digest mismatch for {name}")
    return raw


def _arrays(root, name, digest):
    with np.load(io.BytesIO(_read(root, name, digest)), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def catalog(dataset=None, *, expected_sha256=None):
    """Return dataset directory, digest and episodes keyed by task ID."""
    path = dataset or os.environ.get("RL4GRID_DATASET")
    if not path:
        raise ValueError("pass dataset= or set RL4GRID_DATASET")
    root = Path(path).expanduser().resolve()
    pin = expected_sha256 or os.environ.get("RL4GRID_DATASET_SHA256")
    raw = _read(root, "catalog.json", pin)
    doc = json.loads(raw)
    if doc["schema"] != "rl4grid.dispatch.v2" or not doc["episodes"]:
        raise ValueError("unsupported or empty dataset")
    tasks = {}
    for row in doc["episodes"]:
        i = row["task_id"]
        if type(i) is not int or i < 0 or i in tasks:
            raise ValueError("invalid or duplicate task ID")
        for field in ("case_sha256", "window_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", row[field]):
                raise ValueError("invalid content identifier")
        tasks[i] = row
    return root, _digest(raw), tasks


def build(case, window, start, main, tail, include_tail, binding):
    if (
        any(type(x) is not int for x in (start, main, tail))
        or min(start, main - 1, tail - 4) < 0
    ):
        raise ValueError("invalid episode lengths")
    if float(case["step_minutes"]) != 5:
        raise ValueError("five-minute steps required")
    for k in ("gen", "bus", "branch", "baseMVA", "initial_commitment", "uc_available"):
        if not np.isfinite(case[k]).all():
            raise ValueError(f"nonfinite case field {k}")
    for k in (
        "ramp_up_limit_mw",
        "ramp_down_limit_mw",
        "startup_ramp_mw",
        "shutdown_ramp_mw",
        "max_steps_to_close_gen",
        "max_steps_to_recover_gen",
        "startup_steps_per_gen",
    ):
        x = np.asarray(case[k])
        # Startup output is a signed MW cap. It can equal a negative Pmin.
        floor = case["gen"][:, 9] if k == "startup_ramp_mw" else 0.0
        if x.shape != (len(case["gen"]),) or np.isnan(x).any() or (x < np.minimum(0.,floor)).any():
            raise ValueError(f"invalid generator limits {k}")
    n = DCPNetwork(case)
    count = main + tail + 1
    shapes = dict(
        load_p=(len(case["bus"]),),
        load_q=(len(case["bus"]),),
        renewable=(len(n._renewable_local_ids()),),
        commitment=(n.ng,),
        pg=(n.ng,),
        commands=(n.ng,),
        reserve_delta=(3, n.ng),
    )
    for k, shape in shapes.items():
        a = window[k]
        if (
            a.shape != (count, *shape)
            or a.dtype.kind not in "biuf"
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"invalid {k}")
    if np.any(window["renewable"] < 0):
        raise ValueError("negative renewable availability")

    def records(linear):
        # Recompute all angles from injections, independently of stored dispatch.
        products = case["reserve_policy"]["products"]
        if len(products) != 3:
            raise ValueError("three reserve products required")
        for t, load in enumerate(window["load_p"]):
            pg = window["pg"][t]
            delta = window["reserve_delta"][t]
            theta = linear.angles(n.cg @ pg + n.rhs(load))
            reserve_theta = []
            for p, r in zip(products, delta):
                sign = 1 if p["direction"] == "up" else -1
                stress = load + sign * p["fraction"] * np.maximum(load, 0.0)
                reserve_theta.append(
                    linear.angles(n.cg @ (pg + sign * r) + n.rhs(stress))
                )
            yield dict(
                index=start + t,
                pg=pg,
                commitment=window["commitment"][t],
                commands=window["commands"][t],
                reserve_delta=delta[None],
                theta=theta,
                reserve_theta=np.array([reserve_theta]),
            )

    env = CertifiedDCPEnvironment(
        n,
        window["load_p"],
        window["load_q"],
        window["renewable"],
        records,
        start,
        main,
        include_tail,
    )
    env.binding = binding
    return env


def load(dataset, task_id, include_tail=True, expected_sha256=None):
    root, sha, tasks = catalog(dataset, expected_sha256=expected_sha256)
    if type(task_id) is not int or task_id not in tasks:
        raise ValueError("unknown task ID")
    row = tasks[task_id]
    key = row["case_sha256"]
    case = _arrays(root, f"cases/{key}.npz", key)
    case["reserve_policy"] = json.loads(case["reserve_policy"].item())
    window = _arrays(root, f"windows/{task_id}.npz", row["window_sha256"])
    return build(
        case,
        window,
        row["start_index"],
        row["main_transitions"],
        row["tail"],
        include_tail,
        dict(row, catalog_sha256=sha),
    )
