# Your first policy

Write a deterministic two-bus controller using only the observation and the known layout of the demo. It uses all available wind, sends the remaining demand to the conventional generator and keeps both units online.

## Understand the grid

Bus 1 hosts a conventional unit rated at 120 MW. Bus 2 hosts a 40 MW wind unit and all the demand. The line connecting them has a 110 MW limit. The generator order is conventional first, wind second.

At reset, 56 MW arrives from bus 1 and 24 MW of wind is produced at bus 2. The next interval has slightly different values. Use the two fields prefixed with `dispatch_` to choose that interval's setpoints.

## Dispatch without a reference action

This controller uses the reserve order returned by reset. In the demo, the conventional unit can carry all three products throughout the day.

```python
import numpy as np
import RL4Grid

def policy(obs, order):
    load = float(obs["dispatch_load_p"].sum())
    wind = float(obs["dispatch_renewable_available"][0])
    fractions = {"up_5min": 0.02, "up_20min": 0.05, "down_5min": 0.02}
    return {
        "pg": np.array([load - wind, wind]),
        "commitment": np.ones(2, dtype=np.int8),
        "commands": np.zeros(2, dtype=np.int8),
        "reserve_delta": np.array([[fractions[p] * load, 0.] for p in order]),
    }

env = RL4Grid.make()
obs, meta = env.reset()
while True:
    action = policy(obs, meta["reserve_order"])
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        raise RuntimeError(info["reason"])
    if truncated:
        break
assert obs["index"] == 292 and info["terminal_obligations_closed"]
env.close()
```

The same rule cannot be assumed feasible on a new network. Demand may be spread across islands, power transfers may reach branch limits and a generator may be waiting to start.

## Compare two actions

Save the state before acting. First try the reference. Then restore the same state and curtail 2 MW of wind, replacing it with 2 MW of conventional generation.

```python
import RL4Grid

env = RL4Grid.make()
env.reset()
snapshot = env.get_snapshot()
_, baseline, _, _, _ = env.step(env.reference_action())

env.restore(snapshot)
action = env.reference_action()
action["pg"] += [2., -2.]
_, alternative, _, _, info = env.step(action)
assert info["valid"]
print(round(baseline, 3), round(alternative, 3))
env.close()
```

The two actions give rewards of 1.0 and about 0.917. The extra conventional generation keeps demand balanced, but increases the line flow and reduces wind utilization.

## Move to a learned policy

Keep generator and bus row maps when constructing graph features. Use the active network's branch endpoints and map full bus loads through `obs["bus_ids"]`. Include generator ages and pending reserve allocations so the agent can account for earlier decisions.

A sample from `env.action_space` meets individual field bounds. Nodal balance and time-coupled constraints still need to be enforced. When benchmarking a controller, report any projection or optimization used to convert model outputs into valid actions.
