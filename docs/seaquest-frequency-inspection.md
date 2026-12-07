# Why switching frequency changes Seaquest performance

This is an exploratory investigation of the completed frozen-policy study, using only its existing trajectories. It adds no training or new policy-performance episodes. It compares K=1 with K=100 for all three pairs, plus all three solo references: **900 episodes** over the same 100 environment-seed blocks. Original results and frozen plans are unchanged.

## What the data explain

The direction of the score difference is explained arithmetically by a trade-off between episode duration and scoring rate. **K=1 produces longer mean games for all pairs.** With seed 0 involved, the loss of scoring efficiency overwhelms that extra duration. For seeds 1–2, the extra duration outweighs the smaller efficiency loss. This accounting describes the observed means; it is not a causal mediation analysis.

| Pair | K | Mean return | Mean decisions | Reward per 1,000 decisions |
|---|---:|---:|---:|---:|
| seed0–seed1 | 1 | 2399.0 | 2229.6 | 1076.0 |
| seed0–seed1 | 100 | 3017.7 | 1784.2 | 1691.3 |
| seed0–seed2 | 1 | 2811.6 | 2519.8 | 1115.8 |
| seed0–seed2 | 100 | 3735.7 | 2248.8 | 1661.2 |
| seed1–seed2 | 1 | 6708.6 | 3178.0 | 2111.0 |
| seed1–seed2 | 100 | 6136.2 | 2696.1 | 2276.0 |

Scoring rate here is total reward divided by total decisions, not an unweighted mean of per-episode ratios. Therefore mean return = mean duration × pooled scoring rate exactly. Longer time also changes which states are visited; this does not estimate what would happen if duration could be held fixed.

Every episode in this diagnostic cohort has four recorded life losses. The original episode summaries record no frame-cap endings. Position-valid decision counts (RAM105 zero before/after, no life-loss transition) are also longer at K=1, so the duration pattern is not solely a difference in excluded death/transition frames. This check does not identify causes of life loss.

## Direct K=100 versus K=1 comparison

| Pair | K100 − K1 mean return [three-comparison adjusted interval] | Duration accounting component | Scoring-rate accounting component |
|---|---:|---:|---:|
| seed0–seed1 | +618.7 [+297.9, +936.2] | -616.2 | +1234.9 |
| seed0–seed2 | +924.1 [+491.9, +1352.7] | -376.2 | +1300.3 |
| seed1–seed2 | -572.4 [-1124.4, -5.7] | -1057.1 | +484.7 |

These direct contrasts were chosen after inspecting the primary frequency curves, so they are **post hoc, exploratory**. They use 100,000 common seed-block bootstrap draws, seed 20261205, and Bonferroni adjustment across the three direct comparisons (alpha=.05/3 per interval). Environment seed, exploration seed and initial agent match between K=1 and K=100 in every block. This is a separate new analysis, not a revision of the original 36-contrast primary family. The seed1–seed2 upper endpoint is close to zero and should not be described as strong confirmation.

The symmetric decomposition uses (D100−D1)×(r100+r1)/2 for duration and (r100−r1)×(D100+D1)/2 for rate; the two components sum to the observed return difference. Their units are points. They are accounting terms, not independently estimated causal contributions.

## Evidence of different ways of playing

| Solo policy | Mean return | Reward per 1,000 decisions | Positive-reward decisions per 1,000 | Mean positive reward | Episodes reaching six-diver load proxy |
|---|---:|---:|---:|---:|---:|
| seed0 | 4890.7 | 2247.8 | 69.5 | 32.35 | 88/100 |
| seed1 | 5888.8 | 2253.7 | 112.1 | 20.11 | 0/100 |
| seed2 | 7378.2 | 2248.4 | 112.0 | 20.08 | 0/100 |

Seed 0 frequently accumulates six divers and receives larger rewards per positive-reward decision. Under the active-state measurement rule, seeds 1 and 2 never exceed a three-diver load in these solo traces and receive almost exclusively 20-point reward increments. This is consistent with a collection/return-oriented seed-0 strategy versus more sustained low-value scoring by seeds 1 and 2. It is not an exact classification of every reward as an enemy kill or diver bonus.

The [original Activision manual](https://atariage.com/manual_html_page.php?SoftwareLabelID=424) explains why diver load matters: a full six-diver return yields rewards and changes subsequent enemy scoring, while partial surfacing removes a diver and refills oxygen. Surfacing/progression can also change difficulty, so duration differences need not reflect survival skill on equally difficult states. The manual alone does not identify which mechanism caused a particular trace event. [Primary-source mechanics and RAM limitations](seaquest-mechanics-research.md).

| Pair | K | Positive-reward decisions per 1,000 | Mean positive reward | Episodes reaching six-diver load proxy | Mean raw diver-count increases |
|---|---:|---:|---:|---:|---:|
| seed0–seed1 | 1 | 53.7 | 20.02 | 0/100 | 3.20 |
| seed0–seed1 | 100 | 82.4 | 20.54 | 5/100 | 4.67 |
| seed0–seed2 | 1 | 54.9 | 20.32 | 8/100 | 3.44 |
| seed0–seed2 | 100 | 67.3 | 24.67 | 46/100 | 6.78 |
| seed1–seed2 | 1 | 105.4 | 20.03 | 0/100 | 3.03 |
| seed1–seed2 | 100 | 113.2 | 20.10 | 0/100 | 3.00 |

With seed 0 involved, K=1 reduces the frequency of reward-producing decisions. In pair 0–2, it also reduces the size of positive rewards and the frequency of reaching six divers. Thus the observed loss is not explained by the faster schedule ending games sooner. Longer blocks appear to preserve more productive behavior, although even K=100 remains below both solo returns in the original adjusted analysis.

## Shared-observation action conflict

Each sampled input is the exact shared four-frame stack from the original trajectory, presented to all three frozen policies in evaluation mode. Greedy inference changes no saved action. The same replay then executes the originally requested action and checks the next observation hash, reward, lives, clock, RAM and termination. A stride of 37 decisions covers different offsets within 100-decision blocks; the validation pilot used stride 17.

| Pair | K | Greedy action disagreement | Opposite vertical requests | Opposite horizontal requests | Fire disagreement | Sampled observations |
|---|---:|---:|---:|---:|---:|---:|
| seed0–seed1 | 1 | 93.2% | 23.8% | 30.6% | 50.7% | 6,073 |
| seed0–seed1 | 100 | 89.4% | 16.6% | 24.5% | 50.6% | 4,866 |
| seed0–seed2 | 1 | 88.0% | 27.1% | 24.9% | 47.5% | 6,862 |
| seed0–seed2 | 100 | 86.5% | 19.4% | 20.3% | 46.6% | 6,124 |
| seed1–seed2 | 1 | 83.8% | 8.7% | 27.5% | 39.6% | 8,636 |
| seed1–seed2 | 100 | 80.5% | 5.4% | 24.0% | 36.3% | 7,341 |

Opposite vertical requests mean one policy chooses an UP-containing action and the other a DOWN-containing action on the same observation. [ALE action definitions](https://ale.farama.org/environments/seaquest/#actions). All action-conflict rates are pooled over sampled decisions and descriptive. Observations are temporally dependent and are not independent statistical replicates. The compared schedules also visit different states; a difference in disagreement rates across schedules is not itself a controlled intervention on disagreement.

| Pair | K | Consecutive requested vertical reversals | Consecutive requested horizontal reversals | Actual vertical motion reversals |
|---|---:|---:|---:|---:|
| seed0–seed1 | 1 | 33.4% | 36.4% | 28.9% |
| seed0–seed1 | 100 | 17.0% | 17.3% | 16.6% |
| seed0–seed2 | 1 | 35.6% | 30.9% | 31.2% |
| seed0–seed2 | 100 | 20.8% | 18.5% | 20.2% |
| seed1–seed2 | 1 | 13.3% | 30.9% | 12.0% |
| seed1–seed2 | 100 | 8.9% | 12.3% | 9.1% |

Requested reversals require opposite nonzero directions on consecutive decisions; an intervening neutral request breaks the sequence. Actual motion reversals use logged player-position changes, excluding life-loss transitions, nonzero RAM105 states and jumps larger than 16 pixels. Position and crash-byte semantics remain proxies. Sticky actions mean requested movement need not occur immediately. Reversals are not intrinsically failures: seed 0 also reverses vertically frequently in productive solo play. Horizontal reversals alone cannot explain the pattern: pair 1–2 also reverses frequently at K=1 without the same scoring collapse.

A more specific action check uses only seed-0-generated solo observations, so every policy receives the identical inputs within each subset:

| Carried-diver context | Source episodes represented | Sampled inputs | Policy | UP-containing greedy action | DOWN-containing greedy action |
|---|---:|---:|---|---:|---:|
| six_underwater | 50 | 62 | seed0 | 77.4% | 17.7% |
| six_underwater | 50 | 62 | seed1 | 46.8% | 37.1% |
| six_underwater | 50 | 62 | seed2 | 46.8% | 45.2% |
| zero_to_three_underwater | 100 | 4192 | seed0 | 43.8% | 49.8% |
| zero_to_three_underwater | 100 | 4192 | seed1 | 44.4% | 33.0% |
| zero_to_three_underwater | 100 | 4192 | seed2 | 51.3% | 31.6% |

These subsets require 46<y<=141 and RAM105 zero. The six-diver and lower-load subsets differ in position, oxygen and progress; their differences are not a controlled intervention on diver load. Counts and joint seed0-UP/receiver-DOWN votes are retained in the numerical diagnostics. Repeated frames from the same source episode are not independent replications.

An [explicitly selected shared-state illustration](../data/seaquest-frequency-inspection/shared-state-conflict.png) shows source episode 160010, decision 666, with six visible HUD icons. Greedy outputs are seed0: action 14, seed1: action 5, seed2: action 8. It shows that the policies can issue conflicting vertical requests from the same input; it does not establish how often that occurs or what either continuation would score. [Selection and exact-replay record](../data/seaquest-frequency-inspection/shared-state-example.json).

The strongest supported interpretation is that rapid alternation with seed 0 combines policies that often disagree about vertical movement and exhibit different collection/scoring behavior. Longer blocks reduce reversals and recover scoring efficiency. Seeds 1 and 2 show more similar scoring behavior and less vertical opposition; rapid alternation retains a longer game, which offsets its modestly lower scoring rate. **These associations support a strategy-interference hypothesis, not a proven causal mechanism.** In particular, this replay does not establish why pair 1–2 gains duration at K=1. Firing differences, enemy geometry, progress and the states reached by each composite policy remain alternative or interacting explanations.

## Verification and limits

The final replay exactly reproduces **2,272,681 decisions across 900 episodes**. Oxygen pixels match 61,864/61,864 sampled frames. The collected-diver HUD has 61,777 exact six-slot occupancy matches, 87 ambiguous all-off six-diver blink frames, 0 mismatches and 0 out-of-range counters. Blinking frames are not counted as validated visible six-diver displays. The complete per-value counts and sampled actions are retained in the replay artifacts.

HUD occupancy supports the raw carried-diver counter, not an exact delivery detector. Raw-count increases/decreases near the surface are explicitly proxies; collision, partial surfacing and conversion animation can affect them. We do not assign causes of life loss from oxygen or RAM105, and do not infer that states were absent from training. None of these agents were established as equally skilled. Only three training runs are represented; pairs share agents and seed blocks.

A causal test would need fresh matched states and a controlled change that reduces vertical conflict or preserves a collection sequence while retaining the handoff rate. The current investigation identifies that as a testable explanation; it does not replace such an intervention.

The full Linux suite passed 113 tests, including five new diagnostic tests. Portable return statistics, sampled greedy-action counts and cargo-context counts reproduced exactly, and the frozen primary inputs remain unchanged. [Verification](../data/seaquest-frequency-inspection/verification.json).

## Reproduction and artifacts

[Exploratory settings](../configs/seaquest-frequency-inspection.json) · [Trace summaries](../data/seaquest-frequency-inspection/statistics.json) · [Behavior/action diagnostics](../data/seaquest-frequency-inspection/diagnostics.json) · [Replay validation](../data/seaquest-frequency-inspection/replay-validation.json) · [Return accounting figure](../data/seaquest-frequency-inspection/return-accounting.png) · [Action-conflict figure](../data/seaquest-frequency-inspection/action-conflicts.png)

```sh
# Portable numerical check: no ROM, checkpoints or Torch needed.
python scripts/reproduce-seaquest-inspection.py

# Full reconstruction from existing raw traces:
python scripts/inspect-seaquest-frequency.py
# In the original-dependency Linux image, with local ROM/checkpoints:
python scripts/replay-seaquest-frequency.py
python scripts/seaquest-inspection-example.py
python scripts/report-seaquest-inspection.py
```

Full reconstruction requires ignored raw traces, the licensed ROM, the selected checkpoints, and a new replay output directory. The compact bundle includes episode-level summaries and sampled numeric NPZ action telemetry in a ZIP; it includes no weights, ROM or processed frame stacks. Portable verification recomputes the numerical statistics and action-conflict/cargo counts but cannot repeat emulator or pixel validation. Frozen primary results remain in the [original Seaquest report](seaquest-switching-report.md). Cite the pretrained repository using the supplied [`gogianu2022agents` entry](citation.bib).
