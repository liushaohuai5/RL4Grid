# RL4Grid 2.0 environment checks

On December 18, 2026, we replayed the packaged environment against a
separate, private set of 59 network topologies and 1,940 representative-day
and stress windows. Each instance loaded portable numeric inputs. We tested
the wheel in isolation from the original simulator, solver packages and
dataset preparation scripts.

| Check | Result |
|---|---:|
| Windows passing both initialization and full reference replay | 1,940 / 1,940 |
| Five-minute main transitions | 558,720 |
| Additional transitions required to close obligations | 8,824 |
| Generator starts / stops | 1,721 / 313 |
| Reserve activation path checks | 2,803,300 |
| Nonterminal cross-instance checkpoint comparisons | 17,293 |
| Windows with terminal restore, invalid action rejection and foreign binding rejection | 1,940 |

For each window the test compared the timing, starts, stops, reserve counts
and renewable energy available and used against the original report. It
also checked reward calculations, space membership, pending reserve history,
terminal obligations and the next transition after restoring checkpoints.
An independent read-only diagnostics integration check covered four windows.
All 1,168 lookups left dispatch state unchanged.

The batch used Python 3.9, NumPy 1.26.4, SciPy 1.13.1 and Gymnasium 1.1.1.
The eight public tests also passed in a clean installation with NumPy 2.0.2.
Gymnasium recommends normalizing continuous actions. The API uses physical
MW so that action bounds and violations are interpretable.

These results apply to the specified N-0 trajectories and products. They
do not establish feasibility of arbitrary policies, year-long continuity,
optimal renewable consumption, AC security or dynamic stability. The
public examples and tests require no access to the research dataset.
