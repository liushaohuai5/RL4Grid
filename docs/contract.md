# Dispatch contract

Each instance operates on a single five-minute window. The initial frame
carries the reference commitment and MW output. Initial minimum up and down
history is assumed satisfied. A start command issued for the next frame
matures after the configured delay. A generator cannot go online merely
because it has been off long enough.

## Gymnasium interface

`RL4Grid.make` returns an unwrapped `DispatchEnv`. With `gymnasium.make`,
access custom methods on `env.unwrapped`. Call `reset(seed=...)` before
`step` and after either termination or truncation. The seed initializes the
Gymnasium RNG. It does not resample the selected window.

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

Snapshots are trusted in-memory state copies. They carry startup timers,
reserve history, terminal status, dataset identity, task ID and horizon.
Resume the same trajectory in another instance with
`other.restore(env.get_snapshot())`. Foreign bindings are rejected.
Representative days are independent and cannot be concatenated by index.

A valid final step returns `truncated=True`. Check
`info["terminal_obligations_closed"]` separately before claiming a
closed trajectory. Passing `include_tail=False` stops at the main horizon
even if obligations are outstanding. An invalid action returns
`terminated=True`, the last observation and a reason. Reward definitions
are in the [README](../README.md).

## Portable dataset

A dataset directory has one `catalog.json`, a `cases` directory and a
`windows` directory. Paths are derived locally from integer task IDs and
SHA-256 digests. Do not load untrusted archives. Pin the catalog hash from
a separate trusted channel. The loader requires numeric or Unicode NumPy
arrays, disables pickle and checks file bytes before decoding.

The JSON root has `schema` equal to `rl4grid.dispatch.v2` and an `episodes`
array. Each entry includes `task_id`, `case`, `case_sha256`, `window_sha256`,
`start_index`, `main_transitions` and `tail`. IDs are unique nonnegative
integers. The reference has at least four real steps after the main
horizon. Additional provenance fields are preserved in the binding.
A catalog hash identifies this export. Source-library and seal identifiers
are provenance, separate from verification of the portable bytes.

* `cases/<case_sha256>.npz` contains baseMVA, bus, branch, gen, step_minutes,
  initial_commitment, uc_available, must_run, genfuel, renewable_ids,
  ramp_up_limit_mw, ramp_down_limit_mw, startup_ramp_mw, shutdown_ramp_mw,
  max_steps_to_close_gen, max_steps_to_recover_gen and startup_steps_per_gen.
  Limits and ages follow source generator rows. reserve_policy is a Unicode
  scalar containing JSON with a products list. See the two-bus example for
  product fields.
* `windows/<task_id>.npz` contains load_p, load_q, renewable, pg,
  commitment, commands and reserve_delta. The first dimension is
  1 + main_transitions + tail. Remaining dimensions match the interface
  above. Row zero is the initial condition and has zero start commands.

The loader recomputes base and stressed power flows. It checks the entire
reference before providing an episode, including when the caller requests
only the main horizon. Reference feasibility is distinct from a guarantee
of economic optimality or low renewable curtailment.
