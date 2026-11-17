# Frozen-policy evaluation study

This study measures how sharing control of an Atari game affects pretrained policies. These terms capture definitions supplied in the study proposal; open design choices remain subject to the design interview.

## Language

**Frozen policy**:
A pretrained policy whose learned parameters remain fixed throughout the study.

**Independent agent**:
A frozen policy selected from a distinct training run. Multiple checkpoints from the same training run are correlated and do not constitute independent agents.
_Avoid_: Independent checkpoint

**Approximately score-matched agents**:
Agents whose estimated standalone returns meet a predefined matching criterion. This label does not establish statistical equivalence.
_Avoid_: Equally skilled agents, equivalent agents

**Calibration episodes**:
Episodes used to select checkpoints and define analysis thresholds before final evaluation.

**Final evaluation episodes**:
Episodes reserved for estimating performance after checkpoint selection and analysis thresholds are fixed.

**Agent decision**:
One policy action selection, advancing the game by up to four emulator frames under the modern evaluation protocol.
_Avoid_: Frame when referring to a decision

**Waiting-to-launch state**:
A game state in which no ball is active and play is awaiting a serve. Visual stasis alone does not establish this state.

**Launch-state normalization**:
A common intervention that serves the ball before comparing controllers, so both continuations begin from the same post-launch evaluation state.

**Handoff**:
A change in which policy selects the next action in an ongoing game, preserving the shared observation history and episode timing.

**Paired continuation**:
Two continuations from the same saved evaluation state: one under the source policy and one under the receiving policy.

**Directional handoff effect**:
The receiving policy's continuation return minus the source policy's continuation return from the same saved state over a specified horizon. A negative value indicates worse performance after that handoff.

**Handoff eligibility rate**:
The fraction of source episodes that reach the predefined handoff time before ending.

**Visitation mismatch**:
A difference between handoff observations and observations from the receiving agent's solo trajectories, measured in a fixed shared representation. It does not establish that a state was absent from training.
