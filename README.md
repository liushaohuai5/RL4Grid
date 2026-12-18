# RL4Grid v2

[Documentation website](https://liushaohuai5.github.io/RL4Grid/) · [Quickstart](docs/quickstart.md) · [First policy](docs/policy.md) · [Environment API](docs/contract.md) · [Build the documentation site](web/README.md)

RL4Grid is a Gymnasium environment for five-minute, generator-level dispatch.
It checks a proposed dispatch, commitment, start commands and reserve allocation
on the original bus and branch network. It also checks previously promised
reserve delivery against the evolving dispatch. The simulator uses NumPy and
SciPy. It needs no optimizer license, external power-flow patch or cluster.

## Install and try the two-bus example

Use Python 3.9 or later in a fresh virtual environment.

```sh
git clone --branch rl4grid-v2 https://github.com/liushaohuai5/RL4Grid.git
cd RL4Grid
python -m pip install .
```

```python
import gymnasium as gym
import RL4Grid

env = gym.make("RL4Grid/Dispatch-v2")
obs, info = env.reset(seed=7)
while True:
    action = env.unwrapped.reference_action()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
assert info["valid"] and info["terminal_obligations_closed"]
env.close()
```

The default example is generated analytically in memory. It includes 288 main
transitions and four response steps. The reference action is for regression
tests and imitation learning. It is never part of the policy observation.

## Use an external dataset

```python
import os
import RL4Grid

root, digest, tasks = RL4Grid.catalog(
    os.environ["RL4GRID_DATASET"],
    expected_sha256=os.environ["RL4GRID_DATASET_SHA256"],
)
task_id = min(tasks)
env = RL4Grid.make(dataset=root, task_id=task_id, expected_sha256=digest)
obs, info = env.reset()
snapshot = env.get_snapshot()
result = env.step(env.reference_action())
obs = env.restore(snapshot)
env.close()
```

Each environment uses one topology and one contiguous window. Pass a dataset
directory or set `RL4GRID_DATASET`, then specify the integer task ID. Omitting
both arguments selects the example. Pin the catalog digest from a trusted
source. A digest calculated from a new download alone cannot establish origin.
Loading checks hashes, reconstructs angles and validates the complete reference
including its tail. Reuse the instance with `reset()` between episodes.

## Decision and reward

At index t, the observation includes the realized state, pending reserve
allocations and the exogenous demand and renewable availability for the
interval being dispatched (t+1). This assumes perfect information for that
interval. There are no multistep forecasts. Actions are physically constrained
and a random sample from the action space will generally violate balance.
The environment applies no slack repair.

The default `utilization` reward for a valid step is the fraction of available
renewable MW used, clipped to [0, 1]. With availability at or below the
physical tolerance (1e-7 MW), the reward is 1. The alternative
`reward_mode="feasibility"` gives 0 per valid action. Both give −1 and
terminate on violations without changing physical state. A fixed horizon
truncates the episode. By default the tail participates in the reward.
Use the first 288 transitions for daily MWh statistics. Sum MW times 1/12 h
before computing a daily utilization ratio. A mean of step rewards weights
each interval equally.

## Scope

This is an N-0 steady-state active-power model. The series coefficient is
x/(r²+x²), ignoring taps and phase shifts. Reactive demand is available as
data. The simulator does not check AC feasibility, contingencies or transients.
A validated reference establishes that one trajectory is feasible under
the specified constraints. Policies can still enter states with no feasible
continuation.

The v2 API replaces the legacy simulator. Legacy usage and files remain in
the original Git history. No research dataset is bundled in this release.
See the [portable dataset contract](docs/datasets.md) and
[data provenance](docs/data.md). Run `python -m unittest discover -s tests`
for the local checks.
