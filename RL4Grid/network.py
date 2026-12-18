"""Full-network DC power flow with series-admittance coefficients."""

import copy
import numpy as np
from scipy.sparse import csr_matrix
from .verification_policy import (
    POWER_TOLERANCE_MW,
    ANGLE_TOLERANCE_RAD,
    INTEGER_TOLERANCE,
)

# MATPOWER matrix column indices
BUS_I, BUS_TYPE, GS, VA = 0, 1, 4, 8
NONE, REF = 4, 3
GEN_BUS, GEN_STATUS, PMAX, PMIN = 0, 7, 8, 9
F_BUS, T_BUS, BR_R, BR_X, RATE_A, BR_STATUS, ANGMIN, ANGMAX = 0, 1, 2, 3, 5, 10, 11, 12


class DCPNetwork:
    """Sparse snapshot model; all powers in MW, angles in radians."""

    def __init__(self, case):
        self.case = copy.deepcopy(case)
        self.base = float(case["baseMVA"])
        self.bus_ids = np.flatnonzero(case["bus"][:, BUS_TYPE] != NONE)
        self.bus = case["bus"][self.bus_ids].copy()
        bus_map = {int(v): i for i, v in enumerate(self.bus[:, BUS_I])}
        self.bus[:, BUS_I] = np.arange(len(self.bus))
        self.gen_ids = np.asarray(
            [i for i, g in enumerate(case["gen"]) if int(g[GEN_BUS]) in bus_map],
            dtype=int,
        )
        self.gen = case["gen"][self.gen_ids].copy()
        self.gen[:, GEN_BUS] = [bus_map[int(v)] for v in self.gen[:, GEN_BUS]]
        self.branch_ids = np.asarray(
            [
                i
                for i, b in enumerate(case["branch"])
                if b[BR_STATUS] > 0
                and int(b[F_BUS]) in bus_map
                and int(b[T_BUS]) in bus_map
            ],
            dtype=int,
        )
        self.branch = case["branch"][self.branch_ids].copy()
        for col in (F_BUS, T_BUS):
            self.branch[:, col] = [bus_map[int(v)] for v in self.branch[:, col]]
        self.nb, self.ng = len(self.bus), len(self.gen)
        self.nx = self.nb + self.ng
        initial = np.asarray(
            case.get("initial_commitment", case["gen"][:, GEN_STATUS] > 0), dtype=int
        )
        if initial.shape != (len(case["gen"]),) or not np.isin(initial, [0, 1]).all():
            raise ValueError(
                "initial_commitment must be binary and match generator rows"
            )
        self.eligible = initial[self.gen_ids]
        self.pmin, self.pmax = self.gen[:, PMIN], self.gen[:, PMAX]
        if np.any(self.pmin > self.pmax):
            raise ValueError("Generator Pmin exceeds Pmax")
        self.cg = csr_matrix(
            (np.ones(self.ng), (self.gen[:, GEN_BUS].astype(int), np.arange(self.ng))),
            shape=(self.nb, self.ng),
        )
        br = self.branch
        denom = br[:, BR_R] ** 2 + br[:, BR_X] ** 2
        if not np.all(np.isfinite(denom)) or np.any(denom == 0):
            raise ValueError("invalid in-service branch impedance")
        coefficient = br[:, BR_STATUS] * br[:, BR_X] / denom
        rows = np.arange(len(br))
        f, t = br[:, :2].astype(int).T
        shape = (len(br), self.nb)
        incidence = csr_matrix(
            (
                np.r_[np.ones(len(br)), -np.ones(len(br))],
                (np.r_[rows, rows], np.r_[f, t]),
            ),
            shape=shape,
        )
        flow = csr_matrix(
            (np.r_[coefficient, -coefficient], (np.r_[rows, rows], np.r_[f, t])),
            shape=shape,
        )
        self.bbus = (self.base * (incidence.T @ flow)).tocsr()
        self.rated = np.flatnonzero(
            (self.branch[:, RATE_A] > 0) & (self.branch[:, RATE_A] < 1e10)
        )

    def rhs(self, load):
        return -(np.asarray(load)[self.bus_ids] + self.bus[:, GS])

    def verify(
        self, load, theta, pg, commitment, mw_tol=POWER_TOLERANCE_MW, availability=None
    ):
        """Reconstruct branch flows and nodal balance, independent of makeBdc."""
        theta, pg, commitment = map(np.asarray, (theta, pg, commitment))
        if not all(np.isfinite(x).all() for x in (theta, pg, commitment)):
            return {"valid": False, "reason": "nonfinite_solution"}
        br = self.branch
        f, t = br[:, F_BUS].astype(int), br[:, T_BUS].astype(int)
        denominator = br[:, BR_R] ** 2 + br[:, BR_X] ** 2
        flow = self.base * br[:, BR_X] / denominator * (theta[f] - theta[t])
        net = np.zeros(self.nb)
        np.add.at(net, f, flow)
        np.add.at(net, t, -flow)
        injection = np.asarray(self.cg @ pg).ravel() + self.rhs(load)
        balance = float(np.max(np.abs(net - injection), initial=0.0))
        limit = float(
            np.max(np.abs(flow[self.rated]) - br[self.rated, RATE_A], initial=0.0)
        )
        generator = float(
            max(
                np.max(self.pmin * commitment - pg, initial=0.0),
                np.max(pg - self.pmax * commitment, initial=0.0),
            )
        )
        # Preserve the original MATPOWER sentinel/one-sided-limit semantics,
        # including both nonzero bounds whenever either makes the row active.
        # This check runs for every base and reserve path on the full network.
        difference = theta[f] - theta[t]
        constrained = ((br[:, ANGMIN] != 0) & (br[:, ANGMIN] > -360)) | (
            (br[:, ANGMAX] != 0) & (br[:, ANGMAX] < 360)
        )
        lower = constrained & (br[:, ANGMIN] != 0)
        upper = constrained & (br[:, ANGMAX] != 0)
        angle_violation = float(
            max(
                np.fmax.reduce(
                    np.deg2rad(br[lower, ANGMIN]) - difference[lower], initial=0.0
                ),
                np.fmax.reduce(
                    difference[upper] - np.deg2rad(br[upper, ANGMAX]), initial=0.0
                ),
            )
        )
        integer_error = float(
            np.max(np.abs(commitment - np.round(commitment)), initial=0.0)
        )
        available = self.eligible if availability is None else np.asarray(availability)
        availability_error = float(
            max(
                np.max(commitment - available, initial=0.0),
                np.max(-commitment, initial=0.0),
            )
        )
        refs = np.flatnonzero(self.bus[:, BUS_TYPE] == REF)
        ref_error = float(
            np.max(np.abs(theta[refs] - np.deg2rad(self.bus[refs, VA])), initial=0.0)
        )
        return {
            "valid": bool(
                max(balance, limit, generator) <= mw_tol
                and max(angle_violation, ref_error) <= ANGLE_TOLERANCE_RAD
                and max(integer_error, availability_error) <= INTEGER_TOLERANCE
            ),
            "balance_residual_MW": balance,
            "branch_violation_MW": limit,
            "generator_violation_MW": generator,
            "angle_violation_rad": float(angle_violation),
            "reference_violation_rad": ref_error,
            "integrality_error": integer_error,
            "availability_violation": availability_error,
        }

    def _renewable_local_ids(self):
        if hasattr(self, "_vre"):
            return self._vre
        original_to_local = {
            int(original): local for local, original in enumerate(self.gen_ids)
        }
        self._vre = np.asarray(
            [
                original_to_local[int(g)]
                for g in self.case.get("renewable_ids", [])
                if int(g) in original_to_local
            ],
            dtype=int,
        )

        return self._vre
