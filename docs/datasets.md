# Portable datasets

The public package includes the two-bus example. The research benchmark remains private. If you have a compatible dataset, point the loader at its root and select an episode.

## Open a window

Set `RL4GRID_DATASET` to your dataset directory. Set `RL4GRID_DATASET_SHA256` to the catalog digest from a trusted source. The following example requires both values.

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
print(info["binding"]["case"], obs["index"])
env.close()
```

## Directory layout

```text
dataset/
├── catalog.json
├── cases/
│   └── <case_sha256>.npz
└── windows/
    └── <task_id>.npz
```


A dataset directory has one `catalog.json`, a `cases` directory and a
`windows` directory. Paths are derived locally from integer task IDs and
SHA-256 digests. Do not load untrusted archives. Pin the catalog hash from
a separate trusted channel. The loader requires numeric or Unicode NumPy
arrays, disables pickle and checks file bytes before decoding.

## Catalog and arrays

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

## Validation on load

The loader recomputes base and stressed power flows. It checks the entire
reference before providing an episode, including when the caller requests
only the main horizon. Reference feasibility is distinct from a guarantee
of economic optimality or low renewable curtailment.
