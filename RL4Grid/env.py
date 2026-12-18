"""Gymnasium dispatch interface with explicit one-step demand information."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .dataset import load
from .demo import demo
from .verification_policy import POWER_TOLERANCE_MW


class DispatchEnv(gym.Env):
    """Dispatch one topology and window per instance. Reset rewinds its history."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        task_id=None,
        dataset=None,
        expected_sha256=None,
        include_tail=True,
        reward_mode="utilization",
        render_mode=None,
    ):
        if render_mode is not None:
            raise ValueError("rendering is unavailable")
        if reward_mode not in ("feasibility", "utilization"):
            raise ValueError("unknown reward mode")
        self.reward_mode = reward_mode
        if task_id is None:
            if dataset is not None or expected_sha256 is not None:
                raise ValueError("task_id required for a dataset")
            self.core = demo(include_tail)
        else:
            self.core = load(dataset, task_id, include_tail, expected_sha256)
        n = self.core.model
        self.render_mode = None
        lo = np.minimum(n.pmin, 0.0) - POWER_TOLERANCE_MW
        hi = np.maximum(n.pmax, 0.0) + POWER_TOLERANCE_MW
        self.action_space = spaces.Dict(
            {
                "pg": spaces.Box(lo, hi, dtype=np.float64),
                "commitment": spaces.MultiBinary(n.ng),
                "commands": spaces.MultiBinary(n.ng),
                "reserve_delta": spaces.Box(
                    -POWER_TOLERANCE_MW,
                    np.broadcast_to(hi - lo, (3, n.ng)).copy(),
                    dtype=np.float64,
                ),
            }
        )
        initial = self._observe(self.core.reset()[0])
        self.observation_space = spaces.Dict(
            {
                k: (
                    spaces.Discrete(self.core.start_index + self.core.end_offset + 1)
                    if np.isscalar(v)
                    else (
                        spaces.Box(
                            -1, np.iinfo(np.int32).max, shape=v.shape, dtype=v.dtype
                        )
                        if v.dtype.kind in "iu"
                        else spaces.Box(-1e30, 1e30, shape=v.shape, dtype=v.dtype)
                    )
                )
                for k, v in initial.items()
            }
        )
        self.core.close()

    def _observe(self, obs):
        # At t the policy dispatches t+1. Only that interval's exogenous inputs
        # are known here. No action, future commitment or optimization labels.
        core = self.core
        offset = min(obs["index"] - core.start_index + 1, core.end_offset)
        obs["dispatch_load_p"] = core.loads[offset].copy()
        obs["dispatch_renewable_available"] = core.renewable[offset].copy()
        obs["pending_allocations"] = np.zeros((4, 3, core.model.ng), float)
        obs["pending_positive_load"] = np.zeros((4, len(core.loads[0])), float)
        for item in core.history:
            age = obs["index"] - item["index"]
            obs["pending_allocations"][age] = item["reserve_delta"]
            obs["pending_positive_load"][age] = item["positive_load"]
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("select the task when constructing the environment")
        obs, info = self.core.reset()
        info["reserve_order"] = tuple(p["name"] for p in self.core.products)
        return self._observe(obs), info

    def reference_action(self):
        action = self.core.reference_action()
        return {k: v.astype(self.action_space[k].dtype) for k, v in action.items()}

    def step(self, action):
        if self.core.done:
            raise gym.error.ResetNeeded("reset required before stepping")
        try:
            if not isinstance(action, dict) or set(action) != set(
                self.action_space.spaces
            ):
                raise ValueError("incorrect action keys")
            for k, space in self.action_space.spaces.items():
                x = np.asarray(action[k])
                if (
                    x.dtype.kind not in "biuf"
                    or x.shape != space.shape
                    or not np.isfinite(x).all()
                ):
                    raise ValueError(f"invalid {k}")
        except (TypeError, ValueError, OverflowError) as exc:
            self.core.done = True
            return (
                self._observe(self.core._observation()),
                -1.0,
                True,
                False,
                dict(valid=False, reason=str(exc), state_mutated=False),
            )
        obs, reward, terminated, truncated, info = self.core.step(action)
        if info["valid"]:
            available = float(obs["renewable_available"].sum())
            curtailed = float(np.clip(info["curtailment_mw"], 0.0, available))
            fraction = curtailed / available if available > POWER_TOLERANCE_MW else 0.0
            info.update(available_mw=available, curtailment_fraction=fraction)
            if self.reward_mode == "utilization":
                reward = 1.0 - fraction
        return self._observe(obs), reward, terminated, truncated, info

    def get_snapshot(self):
        return self.core.get_snapshot()

    def restore(self, snapshot):
        return self._observe(self.core.restore(snapshot))

    def close(self):
        self.core.close()
