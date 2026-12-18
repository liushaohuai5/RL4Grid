# Rewards and evaluation

The default reward measures how much of the available renewable power the dispatch uses in this interval. Both reward modes penalize invalid actions identically.

## Select a reward

| Transition | `utilization` | `feasibility` |
|---|---|---|
| Valid with renewable power available | Used MW / available MW, clipped to [0, 1] | 0 |
| Valid with availability ≤ 10⁻⁷ MW | 1 | 0 |
| Invalid | −1 | −1 |

```python
import RL4Grid

env = RL4Grid.make(reward_mode="feasibility")
env.reset()
_, reward, terminated, truncated, info = env.step(env.reference_action())
assert info["valid"] and reward == 0
env.close()
```

The simulator does not assign fuel, startup or no-load costs to these rewards. Keep a separate accounting model if production cost is an evaluation target.

## Measure daily curtailment

Each five-minute interval contributes one twelfth of its MW value in MWh. Sum the energy before taking the ratio. A simple average of rewards gives just as much weight to an interval with 1 MW of wind as one with 100 MW.

```python
import RL4Grid

env = RL4Grid.make()
obs, _ = env.reset()
available = curtailed = 0.0
while True:
    in_day = obs["remaining_main_steps"] > 0
    obs, _, terminated, truncated, info = env.step(env.reference_action())
    if terminated:
        raise RuntimeError(info["reason"])
    if in_day:
        available += info["available_mw"] / 12
        curtailed += info["available_mw"] * info["curtailment_fraction"] / 12
    if truncated:
        break
print(round(available, 2), curtailed / available if available else None)
assert info["terminal_obligations_closed"]
env.close()
```

The example produces 480 MWh of available wind and zero curtailment. The four tail steps are checked but excluded from daily energy. For a day with zero available renewable energy, the daily fraction is undefined.

## Report feasibility separately

Report the proportion of windows completed, the fraction with all terminal obligations closed, and the first violation when an action fails. Compare energy over equal horizons. Counting only the prefix before an early failure can make an infeasible policy look attractive.
