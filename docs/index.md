# RL4Grid

Build and evaluate dispatch policies on a power grid, one five-minute interval at a time. RL4Grid checks your actions against network limits, generator dynamics and reserve commitments.

## What happens in a step?

1. **Observe** the current generators and grid, plus the demand and renewable availability for the next interval.
2. **Dispatch** each generator, choose which units stay online, issue start commands and assign reserve capacity.
3. **Check** the proposed transition. The simulator solves DC power flow, tests reserve delivery and tracks outstanding obligations. An invalid action ends the episode without advancing the physical state.

## What can I run?

The package includes the interactive example above as a Python environment. It runs on a CPU using NumPy and SciPy, with no solver license or external files.

The [benchmark evaluation](validation.md) covers 59 topologies and 1,940 windows. Those research trajectories are separate from the public package. You can use your own [portable dataset](datasets.md).

The model covers intact-network (N-0) active-power dispatch. AC voltage feasibility, contingencies and transient dynamics are outside this release.
