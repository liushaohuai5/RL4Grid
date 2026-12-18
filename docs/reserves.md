# Reserve delivery

A generator can have headroom and still be unable to deliver extra power in time or across a congested line. The environment checks both the immediate reserve allocation and the path to delivery as the baseline dispatch changes.

## Three products

The demo and the validated benchmark calculate the reserve requirement separately for each electrical island. Only positive demand contributes. For an island with 100 MW of positive demand and 10 MW of fixed negative demand, the base for the percentages is 100 MW.

| Product | Direction | Response time | Required at 100 MW |
|---|---|---|---|
| `up_5min` | Up | 5 min | 2 MW |
| `up_20min` | Up | 20 min | 5 MW |
| `down_5min` | Down | 5 min | 2 MW |

Always read the product order from `info["reserve_order"]`. Each row of `reserve_delta` is a nonnegative magnitude in MW. The simulator applies the sign.

## Allocation limits

Only eligible online units can provide upward response. Wind and solar receive no upward credit. The benchmark permits downward renewable response within the available operating range.

For a conventional generator, each upward allocation is limited by headroom and ramp capability over the response interval. The analogous downward limits use footroom and the down ramp. A generator's fast upward allocation cannot exceed its twenty-minute allocation. The 5 MW in the example includes the first 2 MW.

## Follow the response

At a given origin, the simulator increases the positive demand of each bus proportionally. The upward response at 5 minutes is the fast allocation. For elapsed step k from 1 through 4, intermediate allocations follow

$$
r_k = \frac{4-k}{3}r_{5} + \frac{k-1}{3}r_{20}
$$

| Elapsed time | Upward response at 100 MW | Separate downward scenario |
|---|---|---|
| 5 min | 2 MW | 2 MW |
| 10 min | 3 MW | — |
| 15 min | 4 MW | — |
| 20 min | 5 MW | — |

The simulator checks the activated dispatch against the evolving baseline and previously activated output. The downward scenario ends after one step. Each origin is checked separately. Simultaneous forecast errors across origins, post-event recovery and contingencies are outside the test.

## Why an episode has a tail

The last main frame can still commit twenty-minute reserve. Four more frames are needed to check delivery. A pending start or minimum run time can extend this period further. During the tail, the simulator checks existing obligations without scheduling new future reserve paths.

Check `info["terminal_obligations_closed"]` on the final transition. The scheduled end of an episode alone cannot prove that a policy has cleared every obligation.
