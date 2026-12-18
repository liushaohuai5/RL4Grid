# Environment API

Each instance operates on a single five-minute window. The initial frame
carries the reference commitment and MW output. Initial minimum up and down
history is assumed satisfied. A start command issued for the next frame
matures after the configured delay. A generator cannot go online merely
because it has been off long enough.

## Create an environment

```python
import RL4Grid

env = RL4Grid.make(include_tail=True, reward_mode="utilization")
obs, info = env.reset(seed=7)
action = env.reference_action()
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

| Keyword | Default | Effect |
|---|---|---|
| `task_id` | `None` | Select an integer window ID. Omit for the built-in example. |
| `dataset` | `None` | Path to a [portable dataset](datasets.md). Can also use `RL4GRID_DATASET`. |
| `expected_sha256` | `None` | Catalog hash supplied directly or via `RL4GRID_DATASET_SHA256`. |
| `include_tail` | `True` | Continue until the window's obligation tail ends. |
| `reward_mode` | `"utilization"` | Alternative mode is `"feasibility"`. |
| `render_mode` | `None` | The Python environment has no renderer. |

`RL4Grid.make` returns an unwrapped `DispatchEnv`. With `gymnasium.make`,
access custom methods on `env.unwrapped`. Call `reset(seed=...)` before
`step` and after either termination or truncation. The seed initializes the
Gymnasium RNG. It does not resample the selected window.

## Actions

| Action | Shape | Meaning |
|---|---|---|
| pg | G | Active generation for the next frame, in MW |
| commitment | G | Binary online status at that frame |
| commands | G | Binary commands to initiate starts at that frame |
| reserve_delta | 3 × G | Nonnegative MW magnitudes in the product order from reset info |

G counts active-network generator rows, including eligible offline units.
Binary actions use int8, and power actions use float64. A network check
covers branch ratings, voltage angle differences, nodal balance, reference
angles, generator limits, availability and must-run constraints. Reserve
checks use a proportional change to positive bus demand. Negative demand
stays fixed. The two upward allocations are nested. The five-minute and
twenty-minute upward responses interpolate over four steps. The downward
response is delivered in one step. Each origin is a separate scenario.

## Observations

| Observation | Meaning |
|---|---|
| index, remaining_main_steps | Absolute five-minute index and remaining main transitions |
| gen_ids, bus_ids | Zero-based source rows retained in the network |
| commitment, pg | Current state in active generator order |
| on_age, off_age, startup_remaining | Integer step counts, with −1 for no pending start |
| load_p, load_q | Current MW and MVAr in original bus row order |
| renewable_available | Current MW in local renewable order |
| dispatch_load_p, dispatch_renewable_available | Realized inputs for the decision interval, repeated at the final frame |
| pending_allocations, pending_positive_load | Age 0 through 3, newest first, with absent entries zero-filled |

The network is accessible via `env.core.model` for graph construction.
Treat its arrays as read-only. The columns of bus, branch and gen follow
MATPOWER conventions. Use `env.core.model.case["renewable_ids"]` with
`gen_ids` to identify renewable rows. The observation does not expose
a future dispatch plan. `reference_action()` follows the stored trajectory
at the current time. After deviations it can become infeasible.

## Save and restore

Snapshots are trusted in-memory state copies. They carry startup timers,
reserve history, terminal status, dataset identity, task ID and horizon.
Resume the same trajectory in another instance with
`other.restore(env.get_snapshot())`. Foreign bindings are rejected.
Representative days are independent and cannot be concatenated by index.

## Episode boundaries

A valid final step returns `truncated=True`. Check
`info["terminal_obligations_closed"]` separately before claiming a
closed trajectory. Passing `include_tail=False` stops at the main horizon
even if obligations are outstanding. An invalid action returns
`terminated=True`, the last observation and a reason. Reward definitions
are in the [reward guide](rewards.md).

The [portable dataset contract](datasets.md) describes the files used to construct an environment.
