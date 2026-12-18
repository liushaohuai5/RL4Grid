# Quickstart

Run a complete day of dispatch in the bundled two-bus environment. All you need is Python 3.9 or later, Git and a CPU.

## Install from source

Use a fresh virtual environment. Select the v2 branch explicitly because the repository's default branch carries the legacy API.

```bash
git clone --branch rl4grid-v2 https://github.com/liushaohuai5/RL4Grid.git
cd RL4Grid
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

In Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. To test the installed package, open a Python session outside the cloned directory.

## Run a full episode

Importing RL4Grid registers the environment with Gymnasium. The reference action replays a known feasible schedule. Use it to verify your installation before trying your own policy.

```python
import gymnasium as gym
import RL4Grid

env = gym.make("RL4Grid/Dispatch-v2")
obs, info = env.reset(seed=7)
steps = 0
while True:
    action = env.unwrapped.reference_action()
    obs, reward, terminated, truncated, info = env.step(action)
    steps += 1
    if terminated or truncated:
        break

print(steps, info["valid"], info["terminal_obligations_closed"])
env.close()
```

Expected output

```text
292 True True
```

The first 288 transitions cover 24 hours. Four additional steps allow the last twenty-minute reserve commitment to expire. The initial condition at index zero is separate from those transitions.

## Inspect a decision

```python
import RL4Grid

env = RL4Grid.make()
obs, info = env.reset()
print(info["reserve_order"])
print(obs["dispatch_load_p"].sum().round(3))
print(env.reference_action()["pg"].round(3))
env.close()
```

The next load is about 80.109 MW. The reference generator outputs add up to that demand. Predicting a separate setpoint for each unit without enforcing balance will usually lead to immediate termination.

## Troubleshooting

- **Environment not found** — Import `RL4Grid` before calling `gym.make` and check the capital letters in the ID.
- **Wrong package version** — Print `RL4Grid.__file__` and check the interpreter and any older checkout on your Python path.
- **Episode ends on the first step** — Read `info["reason"]`. Restore a snapshot or reset before trying a new action.
- **Unexpectedly slow first load** — The loader checks the whole reference trajectory once per new environment. Reset the same instance when repeating a window.
