# Do handoffs between the existing Breakout policies reduce performance?

**This experiment does not establish a general performance loss from switching.** Replacing seed 0 with either other policy improved continuation reward. The other four directions had negative mean estimates, but their uncertainty intervals included zero. The results therefore support beneficial handoffs in two directions and remain inconclusive about average harm in the other four.

All 600 planned attempts completed in 2,812.09 seconds (46.9 minutes), within the 55-minute limit. Of these, 590 eligible paired comparisons represent 295 distinct source episodes. Every frozen-input, exact-copy, source-trajectory, seed, and reward-total audit passed.

## Results

Effects are unclipped Breakout points over at most 1,000 continuation decisions. Intervals below are the predeclared six-comparison Bonferroni-adjusted bootstrap intervals, targeting approximately 95% family confidence. A positive effect favors handing control to the receiver.

| Source → receiver | Eligible / attempted | Source continues | Receiver takes over | Mean difference | Adjusted interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| seed 0 → seed 1 | 100 / 100 | 15.83 | 53.04 | +37.21 | [+26.62, +48.75] |
| seed 0 → seed 2 | 100 / 100 | 15.83 | 56.09 | +40.26 | [+29.46, +52.53] |
| seed 1 → seed 0 | 99 / 100 | 121.64 | 112.54 | −9.10 | [−44.68, +26.45] |
| seed 1 → seed 2 | 99 / 100 | 121.64 | 102.35 | −19.28 | [−51.16, +11.18] |
| seed 2 → seed 0 | 96 / 100 | 137.16 | 111.85 | −25.30 | [−60.83, +10.37] |
| seed 2 → seed 1 | 96 / 100 | 137.16 | 135.48 | −1.68 | [−33.75, +31.25] |

The secondary, equal-direction average is **+3.68 points**, with a descriptive 95% shared-seed-block bootstrap interval of **[−6.45, +13.59]**. All 20,000 block-bootstrap replicates were valid. This aggregate does not establish an overall increase or decrease, and its interval still allows an average loss. Intervals crossing zero do not demonstrate equivalence or absence of harm. The four inconclusive directional intervals permit substantial losses, so the current sample does not rule those out.

Point estimates and uncertainty differ across directions: the two handoffs away from seed 0 improved the measured return, while reverse-direction estimates were uncertain. No separate formal contrast between opposite-direction effect sizes was predeclared. These are finite-horizon continuation outcomes, not full-episode switching scores; similar calibration full-episode means do not imply similar continuation returns at decision 1,000.

![Directional continuation effects and adjusted intervals](../data/breakout-directional/Breakout-final-eps0.001-0eb3eaa7-5ca0ebde-01fb8992-tau1000-H1000-directional.png)

[Machine-readable results](../data/breakout-directional/directional-report.json), [table CSV](../data/breakout-directional/summary.csv), and [figure PDF](../data/breakout-directional/Breakout-final-eps0.001-0eb3eaa7-5ca0ebde-01fb8992-tau1000-H1000-directional.pdf) retain full precision and provenance.

## What this experiment measures

Three frozen modern DQN policies come from distinct training seeds in [Atari Agents](https://github.com/floringogianu/atari-agents). Each is the final step-50,000,000 checkpoint, selected before observing scores. Their calibration solo means were 174.88, 155.08, and 180.32 points for seeds 0, 1, and 2, respectively, with substantial uncertainty; [calibration details](breakout-calibration-report.md) do not establish equal skill.

For every source policy, run 100 fixed source-episode seeds. At decision 1,000, branch the complete evaluation state: either keep the source policy or replace it with one of the other two policies. Sum unclipped rewards for up to another 1,000 decisions, stopping each branch if its episode ends. The effect is receiving-policy return minus source-policy continuation return. Negative effects mean the handoff reduced reward from that same starting state. An agent decision advances up to four emulator frames.

There are six directions and 600 planned directional attempts, based on 300 distinct source episodes. The two receivers for a given source use the same prefix and source continuation. Episodes ending on or before the handoff are ineligible and are not replaced. Results are conditional on reaching the handoff. Primary epsilon is 0.001, sticky-action probability is 0.25, and the shared four-frame observation history and episode clock are preserved.

The [version-two preregistration](../configs/breakout-directional-preregistration-v2.json), seeds, counts, settings, and hashes were frozen in commit `0907585` before any different-policy outcomes. Per-direction intervals use 20,000 source-episode bootstrap samples, seed 2026, with Bonferroni adjustment for the six planned directions (per-direction alpha 0.05/6). These approximate intervals target 95% family confidence. Pointwise 95% intervals are also saved. The equal-weight average across directions is secondary and descriptive; its bootstrap jointly resamples the 100 common environment-seed blocks, retaining missing outcomes and dependence.

## Restoration and controls

Broader copy controls exposed a native ALE 0.7.4 restore defect: previous sticky actions are outside the serialized emulator state. Four of 28 eligible original controls differed in observations even though every return difference was zero. That batch is invalid; no different-policy effect was measured with it. [Diagnostic evidence](breakout-native-restore-failure.json) and [ADR 0004](adr/0004-reconstruct-sticky-state-from-seeded-action-history.md) record the finding and fix.

The corrected method reconstructs the exact seeded environment by replaying the requested prefix actions, rebuilding observation history and sticky-action state, and asserting agreement with the captured emulator/RNG state and counters. External random-generator states are restored afterward. A real-ROM regression checks both the first post-restore decision and a 1,000-decision continuation. The [new validation](breakout-validation-replay.json) passed, and all 29 eligible copy controls out of 30 attempts had identical actions, rewards, observations, lives, frame counts, and termination traces. The [control audit](breakout-directional-controls-check.json) records zero differences throughout.

## Interpretation limits

This measures one controller replacement at a specified time and horizon for these three policies. It does not establish the effect of repeated switching, other handoff times, other games, or the population of independently trained agents. The policies are not established as equally skilled, so the replacement effect combines policy ability and compatibility with the source's reached states. A loss does not establish memorization or prove that a state was absent from training. No practical-importance threshold or equivalence margin is asserted.

## Reproducibility

Use the prepared original-version Linux environment for full-trace auditing and real-ALE execution. The native Mac OpenCV wheel remains unusable. Python patch level and CPU/CUDA differences are documented in [methods/status](methods-and-status.md).

```sh
bash scripts/linux.sh analyze-directional \
  --preregistration configs/breakout-directional-preregistration-v2.json \
  --main-run results/breakout-directional-v2 \
  --control-run results/breakout-directional-controls-v2 \
  --output results/breakout-directional-analysis-v2 --plots
```

The full audit verifies complete run status, input hashes, frozen checkpoints and environment, exact planned seed tuples, step-level reward totals, identical copy trajectories, and consistent source prefixes/counterfactual continuations across receivers. Raw traces, checkpoints, and ROMs remain local and excluded from Git.

The [portable summary bundle](../data/breakout-directional/bundle.json) includes every eligibility and paired-outcome record, the frozen numerical settings, and hashes. Full run manifests record dependencies, ROM/action mapping, checkpoint hashes, and execution revision `09075853a3fbe5cb6644df138ce8a42b2e7ba512`. Its tracked diff was empty; analysis files were being developed separately. The analyzer was committed as `247c920` before outcomes were inspected. The main trace SHA-256 is `6f9c7d31fbb465db985c85f59a6bbd90b5fd8259e6c721fc2286e60c4ebd0308`; the control trace hash is in the control audit and portable report.

Recompute all numerical estimates and intervals without ROMs, checkpoints, or optional dependencies:

```sh
python3 -m switching reproduce-directional --bundle data/breakout-directional
```

This verifies bundle hashes and exact numerical agreement with the saved analysis. It does not repeat the original full-trace audit. The Linux suite passes all 31 tests, including the real-ROM regression and the directional-analysis rejection cases; typechecking passes.

Pretrained agents and reused components are cited with the repository-supplied [`gogianu2022agents` bibliography entry](citation.bib).
