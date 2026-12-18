"""RL4Grid v2. Import the package to register the Gymnasium ID."""

from gymnasium.envs.registration import register, registry

from .dataset import catalog
from .env import DispatchEnv

__all__ = ["DispatchEnv", "catalog", "make"]

if "RL4Grid/Dispatch-v2" not in registry:
    register(id="RL4Grid/Dispatch-v2", entry_point="RL4Grid:DispatchEnv")


def make(**kwargs):
    """Create the unwrapped dispatch environment."""
    return DispatchEnv(**kwargs)
