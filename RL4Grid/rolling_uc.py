"""Read the temporal limits on the active network."""

import numpy as np


def _local(model, name, default):
    full = np.asarray(
        model.case.get(name, np.full(len(model.case["gen"]), default)), dtype=float
    )
    return full[model.gen_ids]


def temporal_limits(model):
    """Return local generator temporal limits in five-minute steps/MW."""
    minimum_up = _local(model, "max_steps_to_close_gen", 0).astype(int)
    minimum_down = _local(model, "max_steps_to_recover_gen", 0).astype(int)
    startup_steps = _local(model, "startup_steps_per_gen", 0).astype(int)
    effective_down = np.maximum(minimum_down, startup_steps)
    return {
        "ramp_up": _local(model, "ramp_up_limit_mw", np.inf),
        "ramp_down": _local(model, "ramp_down_limit_mw", np.inf),
        "startup_ramp": _local(model, "startup_ramp_mw", np.inf),
        "shutdown_ramp": _local(model, "shutdown_ramp_mw", np.inf),
        "minimum_up": minimum_up,
        "minimum_down": minimum_down,
        "startup_steps": startup_steps,
        "effective_down": effective_down,
    }
