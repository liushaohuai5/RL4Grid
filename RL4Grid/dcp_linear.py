"""Cached DCP angle solves; no slack injection or generation adjustment."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from .zero_flow_angles import leaf_gauge_ties, apply_leaf_gauges


class DCPLinearSolver:
    def __init__(self, model):
        self.model = model
        b = model.bbus
        self.b = b
        active = model.branch[:, 3] != 0.0
        f, t = model.branch[active, :2].astype(int).T
        graph = coo_matrix(
            (np.ones(2 * len(f)), (np.r_[f, t], np.r_[t, f])),
            shape=(model.nb, model.nb),
        ).tocsr()
        count, component = connected_components(graph, directed=False)
        refs = np.flatnonzero(model.bus[:, 1] == 3)
        roots = []
        fixed = np.zeros(model.nb)
        for j in range(count):
            local = refs[component[refs] == j]
            root = int(local[0] if len(local) else np.flatnonzero(component == j)[0])
            roots.append(root)
            fixed[root] = np.deg2rad(model.bus[root, 8]) if len(local) else 0.0
        free = np.ones(model.nb, bool)
        free[roots] = False
        self.free = np.flatnonzero(free)
        self.fixed = fixed
        self.fixed_rhs = np.asarray(b @ fixed).ravel()
        self.matrix = b[self.free][:, self.free].tocsc()
        self.factor = (
            splu(self.matrix, permc_spec="MMD_AT_PLUS_A") if len(self.free) else None
        )
        self.gauge_ties = leaf_gauge_ties(model)

    def angles(self, injection):
        injection = np.asarray(injection, float)
        if injection.shape != (self.model.nb,) or not np.isfinite(injection).all():
            raise ValueError("invalid DCP injection")
        theta = self.fixed.copy()
        if self.factor is not None:
            rhs = injection[self.free] - self.fixed_rhs[self.free]
            x = self.factor.solve(rhs)
            for _ in range(2):
                x += self.factor.solve(rhs - self.matrix @ x)
            theta[self.free] = x
        return apply_leaf_gauges(theta, self.gauge_ties)
