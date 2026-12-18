"""Exact gauge choice for unconstrained-reference leaf islands of zero-X ties.

A pure-resistance branch has zero active DCP susceptance. An unreferenced
leaf island's constant angle offset is free and can satisfy the tie's angle
range without changing injection or any active branch flow. Non-leaf angular
cores remain explicit unsupported constraints, never silently discarded.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def leaf_gauge_ties(model):
    branch = model.branch
    nonzero = branch[:, 3] != 0.0
    f, t = branch[nonzero, :2].astype(int).T
    graph = coo_matrix(
        (np.ones(2 * len(f)), (np.r_[f, t], np.r_[t, f])), shape=(model.nb, model.nb)
    ).tocsr()
    count, comp = connected_components(graph, directed=False)
    anchored = set(comp[np.flatnonzero(model.bus[:, 1] == 3)].tolist())
    edges = {}
    for i in np.flatnonzero(branch[:, 3] == 0.0):
        amin, amax = branch[i, 11:13]
        constrained = (amin != 0 and amin > -360) or (amax != 0 and amax < 360)
        if not constrained:
            continue
        a, b = branch[i, :2].astype(int)
        ca, cb = int(comp[a]), int(comp[b])
        if ca == cb:
            continue
        low = np.deg2rad(amin) if amin != 0 and amin > -360 else -np.inf
        high = np.deg2rad(amax) if amax != 0 and amax < 360 else np.inf
        if low > high:
            raise ValueError("inconsistent zero-flow branch angle interval")
        edges[int(i)] = (ca, cb, a, b, float(np.clip(0.0, low, high)))
    ties = []
    while edges:
        degrees = np.zeros(count, int)
        for ca, cb, _, _, _ in edges.values():
            degrees[ca] += 1
            degrees[cb] += 1
        leaves = [j for j in range(count) if degrees[j] == 1 and j not in anchored]
        if not leaves:
            break
        child = leaves[0]
        line = next(i for i, e in edges.items() if child in e[:2])
        ca, cb, a, b, target = edges.pop(line)
        childbus, parentbus, delta = (a, b, target) if ca == child else (b, a, -target)
        ties.append(
            dict(
                line=line,
                nodes=np.flatnonzero(comp == child),
                child_bus=childbus,
                parent_bus=parentbus,
                child_minus_parent=delta,
            )
        )
    return ties


def apply_leaf_gauges(theta, ties):
    for tie in reversed(ties):
        offset = (
            theta[tie["parent_bus"]]
            + tie["child_minus_parent"]
            - theta[tie["child_bus"]]
        )
        theta[tie["nodes"]] += offset
    return theta
