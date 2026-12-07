# MsPacman solo calibration

This evaluates published frozen modern-DQN policies under the original ALEModern settings. It performs no RL training and establishes neither equal skill nor a general property of policy switching.

| Condition | Episodes | Mean return [pointwise 95% interval] | Mean decisions | Reward / 1000 decisions | Frame caps | Handoff exposure |
|---|---:|---:|---:|---:|---:|---:|
| solo-seed0 | 25 | 4151.60 [3670.40, 4606.40] | 1520.0 | 2731.2 | 0 | 0 |
| solo-seed1 | 25 | 4289.20 [3740.00, 4815.20] | 1581.8 | 2711.6 | 0 | 0 |
| solo-seed2 | 25 | 3415.60 [2955.60, 3898.80] | 1312.3 | 2602.8 | 0 | 0 |

## Operational readiness

| Agent | Median | Positive episodes | Reach decision 250 | Passes screen |
|---|---:|---:|---:|---|
| seed0 | 4410 | 25/25 | 25/25 | True |
| seed1 | 4530 | 25/25 | 25/25 | True |
| seed2 | 3070 | 25/25 | 25/25 | True |

Passing requires median >=1000, at least 20 positive episodes and at least 20 episodes reaching decision 250. These predeclared thresholds screen for task engagement and handoff exposure, not expertise, matching or equivalence.

Passing agents: seed0, seed1, seed2.

A separate fresh-seed switching stage is allowed only with at least two passing agents and must include all passing pairs. Calibration scores are excluded from switching-effect estimates.

![Solo calibration means and pointwise intervals](../data/mspacman-calibration/solo-baselines.png)

## Descriptive action diagnostics

The three greedy policies receive the same shared observation stack at each logged sample, every 37 decisions. Policy indices are translated through the nine-action MsPacman mapping before computing opposing directions. These are requested directions, not validated actual route reversals or collision causes.

| Condition | Requested horizontal reversals / decision pairs | Requested vertical reversals / decision pairs | Positive-reward decisions / 1000 | Life losses |
|---|---:|---:|---:|---:|
| solo-seed0 | 5.7% | 11.8% | 170.4 | 75 |
| solo-seed1 | 5.3% | 10.5% | 167.7 | 75 |
| solo-seed2 | 5.6% | 3.9% | 167.0 | 75 |

Observation samples and life events are temporally dependent. Differences can reflect different state visitation and do not establish incompatible strategies, memorization or states absent from training. K1 handoff windows overlap; their raw counts are not independent trials. No game-specific position, pellet, ghost or death-cause detector was assumed in this pilot.

## Verification and runtime

The independent audit passed 75 episodes and 110,353 decisions, including 3,015 shared-input samples. All 12 identical-copy comparisons and 3 untouched-versus-restored fixed-action replays passed. Checks cover hashes, controllers, boundaries, rewards, clocks, observations, lives, termination and post-handoff windows.

The stage records 2.47 minutes of monotonic elapsed runtime, including controls and setup, with two isolated workers. Collected full-episode decisions divided by that time gives 744.9 decisions/second including overhead; this is not a dedicated single-worker benchmark.

## Methods and limits

Environment seeds begin at 240000; exploration and schedule seeds add 1,000,000 and 2,000,000 respectively. Epsilon is .001, action repetition four, sticky probability .25, reward unclipped and frame limit 108,000. No forced serving, new training or life-loss reset. Network weights, ROM identity, action mapping, upstream revision and dependency versions are in run.json. Every decision boundary preserves the environment, stack and clock.

This third-game test can inform generality, not establish the proposed Seaquest mechanism. Do not pool native scores across games. Three training seeds provide limited population evidence, and passing the readiness screen does not establish comparable or equivalent skill.

[Protocol](mspacman-pilot-protocol.md) · [Checkpoint manifest](../configs/mspacman-checkpoints.json) · [Statistics](../data/mspacman-calibration/statistics.json) · [Audit](../data/mspacman-calibration/trace-audit.json)

```sh
python -m switching.mspacman_pilot analyze \
  --source data/mspacman-calibration \
  --output results/mspacman-calibration-reproduced
```

Portable reproduction recomputes numerical results but does not rerun the emulator. See [complete collection and audit instructions](mspacman-reproduction.md). Raw traces, ROMs and checkpoint weights remain local outside Git. Pretrained agents: supplied [`gogianu2022agents` entry](citation.bib).
