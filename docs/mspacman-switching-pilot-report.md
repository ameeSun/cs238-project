# MsPacman focused switching pilot

This evaluates published frozen modern-DQN policies under the original ALEModern settings. It performs no RL training and establishes neither equal skill nor a general property of policy switching.

The central comparison does not resolve a frequency effect for any pair: every adjusted K1 minus K100 interval includes zero. This does not establish that the frequencies are equivalent.

Both switching schedules produced lower observed mean returns than each constituent solo for every pair. All secondary switching-minus-solo pointwise intervals lie below zero. This is substantial descriptive evidence of a switching loss in this cohort; the solo contrasts were not specified as an adjusted joint confirmatory test. The experiment does not establish the mechanism or equal standalone skill.

| Condition | Episodes | Mean return [pointwise 95% interval] | Mean decisions | Reward / 1000 decisions | Frame caps | Handoff exposure |
|---|---:|---:|---:|---:|---:|---:|
| periodic-seed0-seed1-K1 | 20 | 1886.50 [1709.50, 2117.00] | 1022.1 | 1845.7 | 0 | 20 |
| periodic-seed0-seed1-K100 | 20 | 1913.00 [1679.50, 2158.50] | 926.1 | 2065.7 | 0 | 20 |
| periodic-seed0-seed2-K1 | 20 | 2111.00 [1904.00, 2343.00] | 964.5 | 2188.7 | 0 | 20 |
| periodic-seed0-seed2-K100 | 20 | 1853.00 [1639.50, 2081.50] | 907.2 | 2042.5 | 0 | 20 |
| periodic-seed1-seed2-K1 | 20 | 1962.00 [1818.50, 2119.00] | 999.5 | 1963.0 | 0 | 20 |
| periodic-seed1-seed2-K100 | 20 | 1993.00 [1869.00, 2119.50] | 1001.6 | 1989.8 | 0 | 20 |
| solo-seed0 | 20 | 4156.00 [3665.50, 4637.00] | 1536.3 | 2705.2 | 0 | 0 |
| solo-seed1 | 20 | 4208.50 [3808.00, 4592.50] | 1526.7 | 2756.6 | 0 | 0 |
| solo-seed2 | 20 | 3208.00 [2697.00, 3753.00] | 1277.4 | 2511.4 | 0 | 0 |

## Central pilot comparison

Positive differences favor every-decision switching. Intervals use common seed-block resampling and Bonferroni adjustment across the selected pairs; every pair shares the same bootstrap draws. A constant-sample bootstrap interval does not establish population certainty.

| Pair | K1 − K100 return [pair-family adjusted interval] | Interpretation |
|---|---:|---|
| seed0–seed1 | -26.50 [-402.50, 343.00] | direction unresolved |
| seed0–seed2 | 258.00 [-177.00, 683.34] | direction unresolved |
| seed1–seed2 | -31.00 [-276.00, 217.50] | direction unresolved |

![Direct frequency effects with adjusted intervals](../data/mspacman-switching-pilot/direct-frequency-effects.png)

![Switching returns and constituent solo means](../data/mspacman-switching-pilot/switching-frequency.png)

This is a small, prospective pilot with 20 environment-seed blocks, not a large confirmatory study. Both schedules start with the same agent within each block, with ten starts per member. All episodes are retained, including any ending before a handoff. A zero-containing interval is inconclusive, not evidence of equivalence.

## Secondary solo references

| Pair | K | Solo reference | Switching − solo [pointwise 95% interval] |
|---|---:|---|---:|
| seed0–seed1 | 1 | seed0 | -2269.50 [-2819.50, -1723.49] |
| seed0–seed1 | 1 | seed1 | -2322.00 [-2695.50, -1952.50] |
| seed0–seed1 | 100 | seed0 | -2243.00 [-2809.01, -1628.50] |
| seed0–seed1 | 100 | seed1 | -2295.50 [-2723.50, -1807.50] |
| seed0–seed2 | 1 | seed0 | -2045.00 [-2567.00, -1527.00] |
| seed0–seed2 | 1 | seed2 | -1097.00 [-1706.00, -494.00] |
| seed0–seed2 | 100 | seed0 | -2303.00 [-2853.00, -1782.00] |
| seed0–seed2 | 100 | seed2 | -1355.00 [-1904.00, -843.00] |
| seed1–seed2 | 1 | seed1 | -2246.50 [-2632.00, -1841.00] |
| seed1–seed2 | 1 | seed2 | -1246.00 [-1742.50, -782.00] |
| seed1–seed2 | 100 | seed1 | -2215.50 [-2663.50, -1772.50] |
| seed1–seed2 | 100 | seed2 | -1215.00 [-1754.51, -706.50] |

These secondary intervals are pointwise and descriptive; they are not an adjusted joint test against both solos. The original solo and switching policies need not have equal ability. Pairs share policies and seed blocks and must not be counted as independent training-run replications.

## Descriptive action diagnostics

The three greedy policies receive the same shared observation stack at each logged sample, every 37 decisions. Policy indices are translated through the nine-action MsPacman mapping before computing opposing directions. These are requested directions, not validated actual route reversals or collision causes.

| Condition | Requested horizontal reversals / decision pairs | Requested vertical reversals / decision pairs | Positive-reward decisions / 1000 | Life losses |
|---|---:|---:|---:|---:|
| periodic-seed0-seed1-K1 | 19.1% | 26.6% | 127.2 | 60 |
| periodic-seed0-seed1-K100 | 7.6% | 9.9% | 144.1 | 60 |
| periodic-seed0-seed2-K1 | 22.6% | 20.8% | 130.0 | 60 |
| periodic-seed0-seed2-K100 | 6.1% | 6.7% | 134.6 | 60 |
| periodic-seed1-seed2-K1 | 18.4% | 18.3% | 130.1 | 60 |
| periodic-seed1-seed2-K100 | 6.3% | 7.9% | 136.2 | 60 |
| solo-seed0 | 5.7% | 12.0% | 167.5 | 60 |
| solo-seed1 | 4.8% | 11.4% | 176.0 | 60 |
| solo-seed2 | 5.4% | 4.1% | 162.3 | 60 |

| Pair | K | Samples | Greedy disagreement | Opposed horizontal | Opposed vertical |
|---|---:|---:|---:|---:|---:|
| seed0–seed1 | 1 | 563 | 83.8% | 21.0% | 23.3% |
| seed0–seed1 | 100 | 509 | 84.7% | 22.6% | 18.9% |
| seed0–seed2 | 1 | 530 | 89.2% | 21.9% | 24.3% |
| seed0–seed2 | 100 | 500 | 90.6% | 24.8% | 25.2% |
| seed1–seed2 | 1 | 550 | 88.9% | 18.2% | 16.7% |
| seed1–seed2 | 100 | 553 | 86.6% | 13.2% | 21.9% |

Observation samples and life events are temporally dependent. Differences can reflect different state visitation and do not establish incompatible strategies, memorization or states absent from training. K1 handoff windows overlap; their raw counts are not independent trials. No game-specific position, pellet, ghost or death-cause detector was assumed in this pilot.

## Verification and runtime

The independent audit passed 180 episodes and 203,228 decisions, including 5,583 shared-input samples. All 12 identical-copy comparisons and 3 untouched-versus-restored fixed-action replays passed. Checks cover hashes, controllers, boundaries, rewards, clocks, observations, lives, termination and post-handoff windows.

The stage records 3.81 minutes of monotonic elapsed runtime, including controls and setup, with two isolated workers. Collected full-episode decisions divided by that time gives 888.2 decisions/second including overhead; this is not a dedicated single-worker benchmark.

## Methods and limits

Environment seeds begin at 241000; exploration and schedule seeds add 1,000,000 and 2,000,000 respectively. Epsilon is .001, action repetition four, sticky probability .25, reward unclipped and frame limit 108,000. No forced serving, new training or life-loss reset. Network weights, ROM identity, action mapping, upstream revision and dependency versions are in run.json. Every decision boundary preserves the environment, stack and clock.

This third-game test can inform generality, not establish the proposed Seaquest mechanism. Do not pool native scores across games. Three training seeds provide limited population evidence, and passing the readiness screen does not establish comparable or equivalent skill.

[Protocol](mspacman-pilot-protocol.md) · [Checkpoint manifest](../configs/mspacman-checkpoints.json) · [Statistics](../data/mspacman-switching-pilot/statistics.json) · [Audit](../data/mspacman-switching-pilot/trace-audit.json)

```sh
python -m switching.mspacman_pilot analyze \
  --source data/mspacman-switching-pilot \
  --output results/mspacman-pilot-reproduced
```

Portable reproduction recomputes numerical results but does not rerun the emulator. See [complete collection and audit instructions](mspacman-reproduction.md). Raw traces, ROMs and checkpoint weights remain local outside Git. Pretrained agents: supplied [`gogianu2022agents` entry](citation.bib).
