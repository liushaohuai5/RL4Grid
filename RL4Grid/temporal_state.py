"""Generator history, start commands and physical transition bounds."""

from dataclasses import dataclass
import numpy as np
from .verification_policy import POWER_TOLERANCE_MW


@dataclass
class TemporalState:
    index: int
    commitment: np.ndarray
    pg: np.ndarray
    on_age: np.ndarray
    off_age: np.ndarray
    startup_remaining: np.ndarray

    def arrays(self):
        return {
            name: np.asarray(getattr(self, name)).copy()
            for name in ("commitment", "pg", "on_age", "off_age", "startup_remaining")
        }


def _binary(values, size, name):
    a = np.asarray(values)
    if a.shape != (size,) or not np.isfinite(a).all() or not np.isin(a, [0, 1]).all():
        raise ValueError(name + " must be a binary local generator vector")
    return a.astype(int)


def initialize(index, commitment, pg, limits):
    """History is satisfied; initial online units have completed startup."""
    pg = np.asarray(pg, float)
    u = _binary(commitment, len(pg), "commitment")
    if not np.isfinite(pg).all() or np.any(abs(pg[u == 0]) > POWER_TOLERANCE_MW):
        raise ValueError("invalid initial dispatch")
    return TemporalState(
        int(index),
        u,
        pg.copy(),
        np.where(u, limits["minimum_up"], 0).astype(int),
        np.where(u, 0, limits["minimum_down"]).astype(int),
        np.full(len(u), -1, int),
    )


def bounds(state, limits, commands=None):
    """Legal next commitment, including already issued commands.

    ``commands`` are issued at the NEXT index. -1 means no start underway;
    0 means a previously issued command must come online at the next index.
    """
    ng = len(state.pg)
    cmd = np.zeros(ng, int) if commands is None else _binary(commands, ng, "commands")
    remaining = state.startup_remaining.copy()
    if np.any(cmd & ((state.commitment != 0) | (remaining >= 0))):
        raise ValueError("duplicate command or command for an online generator")
    pending = remaining >= 0
    remaining[pending] -= 1
    remaining[cmd == 1] = np.asarray(limits["startup_steps"])[cmd == 1]
    ready = (remaining == 0) | (pending & (remaining < 0))
    # A countdown of 1 at state t reaches zero at state t+1.
    ready |= pending & (state.startup_remaining == 1)
    ready &= state.commitment == 0
    waiting = (remaining > 0) & (state.commitment == 0)
    lo = np.zeros(ng, int)
    hi = np.ones(ng, int)
    online = state.commitment == 1
    lo[online & (state.on_age < limits["minimum_up"])] = 1
    hi[~online & ~ready] = 0
    hi[waiting] = 0
    lo[ready] = 1
    if np.any(ready & (state.off_age < limits["minimum_down"])):
        raise ValueError("start command matures before minimum down time")
    remaining[ready] = -1
    return lo, hi, remaining


def advance(state, commitment, pg, limits, commands=None, tolerance=POWER_TOLERANCE_MW):
    """Validate one physical transition; returns a fresh state or raises."""
    ng = len(state.pg)
    u = _binary(commitment, ng, "commitment")
    p = np.asarray(pg, float)
    if p.shape != (ng,) or not np.isfinite(p).all():
        raise ValueError("invalid dispatch shape or values")
    lo, hi, remaining = bounds(state, limits, commands)
    if np.any(u < lo) or np.any(u > hi):
        raise ValueError("commitment violates startup or minimum up/down time")
    if np.any(abs(p[u == 0]) > tolerance):
        raise ValueError("offline dispatch is nonzero")
    y = ((u == 1) & (state.commitment == 0)).astype(int)
    z = ((u == 0) & (state.commitment == 1)).astype(int)
    su = np.asarray(limits["startup_ramp"])
    sd = np.asarray(limits["shutdown_ramp"])
    # Avoid inf * 0: inactive terms contribute exactly zero.
    up = np.where(state.commitment == 1, limits["ramp_up"], 0.0) + np.where(y, su, 0.0)
    down = np.where(u == 1, limits["ramp_down"], 0.0) + np.where(z, sd, 0.0)
    if np.any(p - state.pg > up + tolerance) or np.any(state.pg - p > down + tolerance):
        up_bad = np.flatnonzero(p - state.pg > up + tolerance)
        down_bad = np.flatnonzero(state.pg - p > down + tolerance)
        raise ValueError(
            "ramp or startup/shutdown output limit violated; up_gen_rows="
            + str(up_bad[:10].tolist())
            + " down_gen_rows="
            + str(down_bad[:10].tolist())
        )
    age_on = np.where(u, np.where(state.commitment, state.on_age + 1, 1), 0)
    age_off = np.where(u, 0, np.where(state.commitment == 0, state.off_age + 1, 1))
    return TemporalState(state.index + 1, u, p.copy(), age_on, age_off, remaining)


def obligations(state, limits):
    return dict(
        minimum_up_remaining=np.where(
            state.commitment,
            np.maximum(np.asarray(limits["minimum_up"]) - state.on_age, 0),
            0,
        ),
        minimum_down_remaining=np.where(
            state.commitment == 0,
            np.maximum(np.asarray(limits["minimum_down"]) - state.off_age, 0),
            0,
        ),
        startup_remaining=state.startup_remaining.copy(),
    )
