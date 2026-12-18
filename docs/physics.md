# Power flow and commitment

Each step tests a proposed dispatch on the original active network. The environment solves for electrical angles and checks the resulting flows. The policy supplies the active power at every generator, including the generators connected to reference buses.

## DC power flow

For a branch from bus i to bus j, resistance and reactance are in per unit on the system base. Angles are in radians and flow is in MW.

$$
F_{ij} = S_{\mathrm{base}}\,\frac{x_{ij}}{r_{ij}^2+x_{ij}^2}(\theta_i-\theta_j)
$$

The DCP model ignores transformer taps and phase shifts. A zero-reactance line with nonzero resistance carries zero active flow in this formulation. Zero resistance and zero reactance together are undefined.

At each bus, the sum of oriented outgoing flows equals active injection after demand and shunt consumption.

$$
\sum_{j} F_{ij} = \sum_{g\in G_i} P_g - D_i - G_{s,i}
$$

Negative demand contributes fixed injection. The reference angle removes the angular degree of freedom. No generator automatically makes up a shortfall. The environment checks each applicable MW rating and angle-difference bound, including during reserve deployment.

## Generator output and ramping

Let u denote binary online status, y a transition from off to on, and z a transition from on to off. The dispatch must respect the commitment-scaled operating range.

$$
P_g^{\min} u_{g,t} \le P_{g,t} \le P_g^{\max} u_{g,t}
$$

Available wind and solar power provide additional upper bounds. Eligibility and must-run restrictions also apply. For an individual generator, the two transition limits are

$$
P_t-P_{t-1} \le RU\,u_{t-1}+SU\,y_t
$$

$$
P_{t-1}-P_t \le RD\,u_t+SD\,z_t
$$

RU and RD are MW per five-minute step. SU caps output on the first online frame, and SD caps output on the last online frame before shutdown. If SU equals a positive minimum output, a starting unit must enter at that minimum.

## Startup and minimum times

A command at frame k for a unit with a two-step delay requires synchronization at k + 2. The unit stays offline during preparation. Minimum downtime must be satisfied by synchronization. Minimum uptime restricts subsequent shutdown.

The starting state assumes previous minimum times have been satisfied. A long offline history alone cannot start a unit. Issuing a duplicate command while startup is pending is invalid.

## Implementation map

| Stage | Implementation |
|---|---|
| Load and check a reference | [dataset.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/dataset.py), [trajectory_validation.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/trajectory_validation.py) |
| Compute candidate generator state | [temporal_state.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/temporal_state.py) |
| Solve angles and check branch flows | [dcp_linear.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/dcp_linear.py), [network.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/network.py) |
| Validate deployment paths | [reserve_paths.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/reserve_paths.py) |
| Commit a valid transition and calculate reward | [certified_env.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/certified_env.py), [env.py](https://github.com/liushaohuai5/RL4Grid/blob/rl4grid-v2/RL4Grid/env.py) |

The simulator uses a 10⁻⁷ MW power tolerance and a 10⁻⁷ radian angle tolerance. Use float64 setpoints when evaluating balance.
