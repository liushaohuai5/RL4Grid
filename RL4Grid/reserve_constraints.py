"""Online reserve eligibility and island-level deployment checks."""

import numpy as np
from .verification_policy import POWER_TOLERANCE_MW
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def reserve_data(model):
    # Topology, fuel eligibility and ramps are immutable for the episode.
    if hasattr(model, "_reserve_data"):
        return model._reserve_data
    if "products" not in model.case["reserve_policy"]:
        raise ValueError("explicit reserve products required")
    br = model.branch[model.branch[:, 3] != 0.0]
    f, t = br[:, 0].astype(int), br[:, 1].astype(int)
    adjacency = coo_matrix(
        (np.ones(2 * len(f)), (np.r_[f, t], np.r_[t, f])), shape=(model.nb, model.nb)
    ).tocsr()
    count, component = connected_components(adjacency, directed=False)
    fuel = model.case.get("genfuel", ["unknown"] * len(model.case["gen"]))
    selected = np.asarray([fuel[g] not in ("wind", "solar") for g in model.gen_ids])
    selected[model._renewable_local_ids()] = False
    ids = np.flatnonzero(selected & (model.pmax > 0.0))
    from .reserve_products import product_data

    data = dict(
        component=component,
        count=count,
        ids=ids,
        generator_component=component[model.gen[:, 0].astype(int)],
    )
    model._reserve_data = product_data(model, data)
    return model._reserve_data


def verify_reserves(
    model, loads, pg, commitment, tolerance=POWER_TOLERANCE_MW, certificate=None
):
    from .reserve_products import verify_products

    return verify_products(
        model, loads, pg, commitment, reserve_data(model), certificate, tolerance
    )
