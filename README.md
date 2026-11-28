# CS238 Project: Pendulum Policy Handoffs

How does a reinforcement learning policy continue from a state reached by another policy? In this experiment, two pretrained Soft Actor-Critic policies each ran `Pendulum-v1` episodes from the same ten reset seeds. Both policies then continued from each simulator state saved after steps 25 and 150. The experiment recorded 20 original episodes, 40 snapshots, 80 continuations, and 13,000 transitions.

The policies averaged −131.17 and −132.74 on their standalone episodes. Relative to the original donor's continuation from the same state, switching from A to B changed mean return by −0.151 after step 25 and −0.054 after step 150. Switching from B to A changed it by +0.109 and +0.055, respectively. A separate restoration check reproduced all 1,350 transitions when the donor resumed its own saved state. The two policies have different weights, but conflicting seed metadata leave their independent training unconfirmed.

- [Experiment setup and reproduction commands](handoff/README.md)
- [Observations and limitations](handoff/observations.md)
- [Results index](handoff/results/README.md) with raw data, tables, figures, and restoration diagnostics
- [Evaluation code](handoff/src/) and [state adapter tests](handoff/tests/)
