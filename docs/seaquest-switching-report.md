# Seaquest switching study

This fresh frozen-policy evaluation tests the three published modern-DQN training runs, all three pairs, four periodic switching frequencies, and all six directional paired handoffs. The agents are independently trained; their solo scores differ and skill equivalence is not established.

**Main results:** the 36-contrast full-game family supports switching returns below both constituent solos in 8/12 pair/frequency conditions and above both in 0/12. The separate six-direction paired family supports 2 negative and 1 positive continuation effects. Unresolved intervals are not equivalence findings.

At the fastest tested frequency, K=1:

- seed0–seed1: lower than both solos.
- seed0–seed2: lower than both solos.
- seed1–seed2: no resolved improvement or decrease against both solos.

For seed0–seed1, seed0–seed2, the adjusted intervals support lower returns than both solos at **every tested K**. The losses are therefore relative to either solo choice, including the lower-scoring constituent. This establishes a cost of those particular policy combinations under the tested protocol; it does not isolate a penalty between equally skilled agents.

## Full-game results

| Solo agent | Episodes | Mean episode return [pointwise 95% interval] |
|---|---:|---:|
| seed0 | 100 | 4890.70 [4549.40, 5222.70] |
| seed1 | 100 | 5888.80 [5604.39, 6169.20] |
| seed2 | 100 | 7378.20 [7109.60, 7635.40] |

| Pair | K | Mean switching return [pointwise 95% interval] | Episodes with actual handoffs |
|---|---:|---:|---:|
| seed0–seed1 | 1 | 2399.00 [2262.40, 2546.40] | 100/100 |
| seed0–seed1 | 10 | 3721.20 [3509.00, 3933.40] | 100/100 |
| seed0–seed1 | 100 | 3017.70 [2797.50, 3239.00] | 100/100 |
| seed0–seed1 | 1000 | 4133.20 [3869.90, 4400.40] | 100/100 |
| seed0–seed2 | 1 | 2811.60 [2663.40, 2969.10] | 100/100 |
| seed0–seed2 | 10 | 3729.40 [3482.20, 3974.50] | 100/100 |
| seed0–seed2 | 100 | 3735.70 [3432.60, 4044.50] | 100/100 |
| seed0–seed2 | 1000 | 4101.10 [3791.00, 4415.20] | 99/100 |
| seed1–seed2 | 1 | 6708.60 [6374.00, 7037.80] | 100/100 |
| seed1–seed2 | 10 | 6388.60 [6139.40, 6631.00] | 100/100 |
| seed1–seed2 | 100 | 6136.20 [5841.99, 6422.80] | 100/100 |
| seed1–seed2 | 1000 | 6516.00 [6234.60, 6788.80] | 100/100 |

[Frequency curves](../data/seaquest-switching-final/switching-frequency.png) · [Adjusted effect intervals](../data/seaquest-switching-final/full-game-effects.png)

Every switching condition contains 100 episodes, with exactly 50 starting with each member. All 1,500 episodes are retained, including episodes ending before a scheduled handoff. K counts agent decisions, each up to four emulator frames. Solos are reused across comparisons, not counted repeatedly as independent episodes.

| Pair | K | Reference | Switching − reference [family-adjusted interval] | Supported sign |
|---|---:|---|---:|---|
| seed0–seed1 | 1 | seed0 | -2491.70 [-3065.26, -1885.40] | Decrease |
| seed0–seed1 | 1 | seed1 | -3489.80 [-3997.51, -2966.78] | Decrease |
| seed0–seed1 | 1 | Solo mean (descriptive) | -2990.75 [-3405.46, -2544.17] | Decrease |
| seed0–seed1 | 10 | seed0 | -1169.50 [-1818.98, -498.10] | Decrease |
| seed0–seed1 | 10 | seed1 | -2167.60 [-2748.13, -1579.49] | Decrease |
| seed0–seed1 | 10 | Solo mean (descriptive) | -1668.55 [-2173.30, -1142.08] | Decrease |
| seed0–seed1 | 100 | seed0 | -1873.00 [-2517.30, -1247.94] | Decrease |
| seed0–seed1 | 100 | seed1 | -2871.10 [-3505.77, -2235.43] | Decrease |
| seed0–seed1 | 100 | Solo mean (descriptive) | -2372.05 [-2915.37, -1835.65] | Decrease |
| seed0–seed1 | 1000 | seed0 | -757.50 [-1395.78, -101.68] | Decrease |
| seed0–seed1 | 1000 | seed1 | -1755.60 [-2329.55, -1184.87] | Decrease |
| seed0–seed1 | 1000 | Solo mean (descriptive) | -1256.55 [-1760.27, -749.81] | Decrease |
| seed0–seed2 | 1 | seed0 | -2079.10 [-2700.99, -1445.16] | Decrease |
| seed0–seed2 | 1 | seed2 | -4566.60 [-5031.62, -4077.54] | Decrease |
| seed0–seed2 | 1 | Solo mean (descriptive) | -3322.85 [-3744.58, -2894.89] | Decrease |
| seed0–seed2 | 10 | seed0 | -1161.30 [-1841.64, -478.84] | Decrease |
| seed0–seed2 | 10 | seed2 | -3648.80 [-4221.12, -3045.66] | Decrease |
| seed0–seed2 | 10 | Solo mean (descriptive) | -2405.05 [-2921.11, -1881.78] | Decrease |
| seed0–seed2 | 100 | seed0 | -1155.00 [-1887.94, -402.18] | Decrease |
| seed0–seed2 | 100 | seed2 | -3642.50 [-4293.33, -2955.54] | Decrease |
| seed0–seed2 | 100 | Solo mean (descriptive) | -2398.75 [-3006.02, -1771.79] | Decrease |
| seed0–seed2 | 1000 | seed0 | -789.60 [-1440.32, -116.44] | Decrease |
| seed0–seed2 | 1000 | seed2 | -3277.10 [-3908.64, -2613.89] | Decrease |
| seed0–seed2 | 1000 | Solo mean (descriptive) | -2033.35 [-2565.66, -1485.48] | Decrease |
| seed1–seed2 | 1 | seed1 | +819.80 [+87.38, +1561.33] | Increase |
| seed1–seed2 | 1 | seed2 | -669.60 [-1412.40, +79.91] | Sign unresolved |
| seed1–seed2 | 1 | Solo mean (descriptive) | +75.10 [-603.57, +737.26] | Sign unresolved |
| seed1–seed2 | 10 | seed1 | +499.80 [-53.80, +1061.82] | Sign unresolved |
| seed1–seed2 | 10 | seed2 | -989.60 [-1580.16, -377.71] | Decrease |
| seed1–seed2 | 10 | Solo mean (descriptive) | -244.90 [-722.93, +245.23] | Sign unresolved |
| seed1–seed2 | 100 | seed1 | +247.40 [-376.67, +876.20] | Sign unresolved |
| seed1–seed2 | 100 | seed2 | -1242.00 [-1839.36, -614.29] | Decrease |
| seed1–seed2 | 100 | Solo mean (descriptive) | -497.30 [-1032.59, +39.18] | Sign unresolved |
| seed1–seed2 | 1000 | seed1 | +627.20 [+54.24, +1203.13] | Increase |
| seed1–seed2 | 1000 | seed2 | -862.20 [-1402.40, -324.80] | Decrease |
| seed1–seed2 | 1000 | Solo mean (descriptive) | -117.50 [-582.94, +333.06] | Sign unresolved |

Across the 24 comparisons against individual solo policies, the prespecified family-adjusted intervals support 19 decreases and 2 increases; the remaining signs are unresolved. These are dependent contrasts, not independent replications.

All 36 full-game contrasts use two-sided Bonferroni intervals (alpha=.05/36 each), with 100,000 common environment-seed-block bootstrap draws. Pointwise return intervals in the first tables are descriptive. A confidence interval containing zero does not establish equivalence or absence of a meaningful effect. The constituent solo mean is a descriptive reference, not an exact causal counterfactual. The design does not include a primary direct K-versus-K contrast; numerical ordering of frequencies alone does not establish that one frequency is better.

## Paired directional handoffs

| Source | Attempted | Eligible at τ=1000 | Eligibility rate |
|---|---:|---:|---:|
| seed0 | 100 | 97 | 97.0% |
| seed1 | 100 | 100 | 100.0% |
| seed2 | 100 | 100 | 100.0% |

| Handoff | Source episodes | Receiver − source return [family-adjusted interval] | Supported sign |
|---|---:|---:|---|
| seed0 → seed1 | 97 | -12.06 [-275.12, +249.18] | Sign unresolved |
| seed0 → seed2 | 97 | -143.20 [-414.02, +120.31] | Sign unresolved |
| seed1 → seed0 | 100 | -832.40 [-989.20, -671.00] | Decrease |
| seed1 → seed2 | 100 | +172.80 [+73.20, +295.40] | Increase |
| seed2 → seed0 | 100 | -875.60 [-987.40, -768.93] | Decrease |
| seed2 → seed1 | 100 | -56.00 [-132.00, +9.80] | Sign unresolved |

Positive differences favor handing control to the receiver; negative differences favor letting the source continue. Each branch starts from the identical emulator state, sticky-action reconstruction, observation history, clock and external randomness. Branches run for H=1000 decisions or until game over. Eligible episodes supply three branches, with the source branch reused across its two directional comparisons.

The six primary directions use source-episode bootstrap resampling and two-sided Bonferroni intervals (alpha=.05/6 each). Receiver branches stay with their source episode; shared source draws preserve dependence. These intervals form a separately declared family from the full-game question. No pooled cross-family 5% error-rate claim is made. Results are conditional on surviving to τ and do not estimate arbitrary-time handoff effects.

Source × receiver continuation values, mean [pointwise 95% interval]:

| Source of state | seed0 continues | seed1 continues | seed2 continues |
|---|---:|---:|---:|
| seed0 | 1863.81 [1675.77, 2056.81] | 1851.75 [1693.09, 2014.74] | 1720.62 [1552.88, 1888.77] |
| seed1 | 1497.20 [1402.40, 1590.60] | 2329.60 [2227.40, 2420.40] | 2502.40 [2441.20, 2558.20] |
| seed2 | 1668.20 [1593.60, 1739.00] | 2487.80 [2437.60, 2531.00] | 2543.80 [2502.00, 2580.80] |

[Directional handoff figure](../data/seaquest-switching-final/directional-handoffs.png)

Within each row policies face the same saved states. Different rows contain different source-generated distributions. Opposite directions are therefore not a controlled reversal on one common state distribution. A directional effect can reflect unequal policy ability, context-specific control or incompatibility. It does not by itself identify which mechanism applies or show training-state memorization.

## Secondary oxygen-context breakdown

| Handoff | Context | Source episodes | Receiver − source [pointwise 95% interval] | Caution |
|---|---|---:|---:|---|
| seed0 → seed1 | low | 4 | +22.50 [-15.00, +52.50] | Fewer than 20 states |
| seed0 → seed1 | normal | 85 | +29.76 [-184.82, +242.47] |  |
| seed0 → seed1 | unclassified | 8 | -473.75 [-1126.25, +131.25] | Fewer than 20 states |
| seed0 → seed2 | low | 4 | -65.00 [-135.00, +5.00] | Fewer than 20 states |
| seed0 → seed2 | normal | 85 | -92.00 [-307.65, +122.00] |  |
| seed0 → seed2 | unclassified | 8 | -726.25 [-1402.50, -105.00] | Fewer than 20 states |
| seed1 → seed0 | low | 16 | -400.00 [-690.00, -96.25] | Fewer than 20 states |
| seed1 → seed0 | normal | 74 | -940.81 [-1062.97, -816.49] |  |
| seed1 → seed0 | unclassified | 10 | -722.00 [-1156.00, -294.00] | Fewer than 20 states |
| seed1 → seed2 | low | 16 | +246.25 [+47.50, +473.75] | Fewer than 20 states |
| seed1 → seed2 | normal | 74 | +127.57 [+51.62, +220.54] |  |
| seed1 → seed2 | unclassified | 10 | +390.00 [+80.00, +810.00] | Fewer than 20 states |
| seed2 → seed0 | low | 1 | -520.00 (one state; no informative interval) | Fewer than 20 states |
| seed2 → seed0 | normal | 98 | -875.10 [-957.76, -794.69] |  |
| seed2 → seed0 | unclassified | 1 | -1280.00 (one state; no informative interval) | Fewer than 20 states |
| seed2 → seed1 | low | 1 | +240.00 (one state; no informative interval) | Fewer than 20 states |
| seed2 → seed1 | normal | 98 | -55.71 [-111.22, -5.51] |  |
| seed2 → seed1 | unclassified | 1 | -380.00 (one state; no informative interval) | Fewer than 20 states |

| Handoff | Low states | Normal states | Low − normal difference [pointwise 95% interval] | Caution |
|---|---:|---:|---:|---|
| seed0 → seed1 | 4 | 85 | -7.26 [-225.38, +208.88] | Fewer than 20 states in a context |
| seed0 → seed2 | 4 | 85 | +27.00 [-199.15, +254.15] | Fewer than 20 states in a context |
| seed1 → seed0 | 16 | 74 | +540.81 [+225.30, +870.20] | Fewer than 20 states in a context |
| seed1 → seed2 | 16 | 74 | +118.68 [-100.17, +358.48] | Fewer than 20 states in a context |
| seed2 → seed0 | 1 | 98 | +355.10 (descriptive only; one state in a context) | Fewer than 20 states in a context |
| seed2 → seed1 | 1 | 98 | +295.71 (descriptive only; one state in a context) | Fewer than 20 states in a context |

[Oxygen-context figure](../data/seaquest-switching-final/oxygen-contexts.png)

Low means RAM oxygen 1–16, normal means 17–64, with underwater position and no crash flag. All other states remain unclassified. The corrected pixel check is required at the saved state. The previously validated decoder recognizes both white and dark warning-phase remaining oxygen. These are secondary observational subgroup intervals without multiplicity adjustment, with a small-group warning below 20 episodes. Differences in progress, geometry and difficulty can confound oxygen-context comparisons; a loss or death is not attributable to oxygen from this analysis alone.

A context represented by only one source episode has no useful bootstrap estimate of its population uncertainty. Its raw bootstrap interval, retained in the numerical file for transparency, is not displayed as inferential evidence here. Small-context low-minus-normal differences cannot establish an oxygen-specific mechanism.

Saved-state oxygen pixel checks matched in 297/297 eligible states. Failed checks are retained in the primary analysis with unclassified oxygen context.

## Descriptive episode diagnostics

The corrected oxygen check matched 149,700/149,700 sampled full-game frames. Pixel measurements are read-only and change no actions or rewards.

| Condition | Mean decisions | Episodes reaching frame cap | Handoffs | Life-loss windows | Termination windows |
|---|---:|---:|---:|---:|---:|
| periodic-seed0-seed1-K1 | 2229.6 | 0/100 | 222,861 | 4,000 | 1,000 |
| periodic-seed0-seed1-K10 | 2107.4 | 0/100 | 21,024 | 400 | 100 |
| periodic-seed0-seed1-K100 | 1784.2 | 0/100 | 1,729 | 32 | 2 |
| periodic-seed0-seed1-K1000 | 2122.3 | 0/100 | 164 | 2 | 0 |
| periodic-seed0-seed2-K1 | 2519.8 | 0/100 | 251,879 | 4,000 | 1,000 |
| periodic-seed0-seed2-K10 | 2379.7 | 0/100 | 23,745 | 400 | 100 |
| periodic-seed0-seed2-K100 | 2248.8 | 0/100 | 2,197 | 32 | 8 |
| periodic-seed0-seed2-K1000 | 2189.7 | 0/100 | 172 | 5 | 1 |
| periodic-seed1-seed2-K1 | 3178.0 | 0/100 | 317,700 | 4,000 | 1,000 |
| periodic-seed1-seed2-K10 | 2803.3 | 0/100 | 27,985 | 400 | 100 |
| periodic-seed1-seed2-K100 | 2696.1 | 0/100 | 2,652 | 35 | 11 |
| periodic-seed1-seed2-K1000 | 2920.0 | 0/100 | 251 | 6 | 1 |
| solo-seed0 | 2175.8 | 0/100 | 0 | 0 | 0 |
| solo-seed1 | 2612.9 | 0/100 | 0 | 0 | 0 |
| solo-seed2 | 3281.6 | 0/100 | 0 | 0 | 0 |

Post-handoff windows extend up to ten decisions and can end early. Event counts have very different exposure across K, and frequent-switching windows overlap. They are neither independent trials nor estimates of excess life loss attributable to switching. A frame-cap termination can coincide with game over and is not assigned a unique cause.

## Controls, provenance and limitations

Before different-policy collection, all six mid-game identical-copy comparisons, all six durable snapshot replays, and all 24 periodic copy comparisons passed exact trajectory checks. The mid-game controls compare an untouched continuation with restored play; restoring uses seeded requested-action reconstruction to recover hidden sticky-action history omitted by ALE 0.7.4 native cloning. All four K values and both starting orders were exercised for every agent.

The frozen implementation preserves the original ALEModern dynamics: four stacked 84×84 grayscale observations, action repetition four, sticky probability .25, epsilon .001, unclipped evaluation rewards, and a 108,000-emulator-frame limit. Evaluation uses model.eval() and gradient-free inference. No serving assistance, FIRE reset, life-loss reset, new training or checkpoint reselection was used. Dependency, ROM, checkpoint and action-mapping identities are in `run.json`; checkpoints and ROM remain local.

Full-game seeds 160000–160099 and paired source seeds 165000–165099, 166000–166099 and 167000–167099 are fresh and disjoint from calibration/controls. Exploration and schedule seeds are respectively environment seed +1,000,000 and +2,000,000. Counts, endpoints, thresholds and analysis were frozen locally before outcomes, not externally registered. The fixed cohort was not enlarged after inspecting effects.

Ten-decision post-handoff events are descriptive; K=1 windows overlap and must not be treated as independent samples. The frequency result is specific to deterministic periodic schedules; other timing rules require separate evaluation. Only three training runs are available; policy pairs share agents and seeds. The study establishes neither score equivalence nor a general property of RL policies. It does not measure whether states appeared during training. Full-game performance and conditional continuation performance answer different questions and should not be merged into a single effect.

Final verification: 108 Linux tests passed; typechecking passed for 41 evaluation modules; raw trace audit passed; compact numerical results reproduced byte for byte; all frozen study inputs remain unchanged.

The independent audit reconciled 1,500 complete full games (3,724,922 decisions), 300 source attempts (299,502 prefix decisions), and 891 matched continuations (825,709 continuation decisions). The collection records 87.6 minutes of monotonic elapsed runtime with two isolated CPU workers, from 2026-12-04T19:52:36Z to 2026-12-04T23:43:24Z. Analysis, audits and video export add separate time; host suspension can make calendar elapsed time differ.

## Illustrative replays

For each direction and each nonzero sign, select the effect nearest that sign cohort's median, breaking ties by source episode ID. This presentation rule was written during collection before inspecting different-policy outcomes. It conditions on the observed sign and does not show its prevalence or establish a mechanism. Missing signs supply no clip. Both panels' saved requested actions reproduce the recorded observations, rewards, lives, clocks and termination exactly. Terminated panels hold their final frame and are labeled.

| Direction | Example sign | Episode | Observed delta | Verified side-by-side clip (local) |
|---|---|---|---:|---|
| seed0 → seed1 | negative | 165012 | -440 | [MP4](../results/seaquest-switching-videos/seed0-to-seed1-negative-165012.mp4) |
| seed0 → seed1 | positive | 165094 | +420 | [MP4](../results/seaquest-switching-videos/seed0-to-seed1-positive-165094.mp4) |
| seed0 → seed2 | negative | 165063 | -240 | [MP4](../results/seaquest-switching-videos/seed0-to-seed2-negative-165063.mp4) |
| seed0 → seed2 | positive | 165048 | +450 | [MP4](../results/seaquest-switching-videos/seed0-to-seed2-positive-165048.mp4) |
| seed1 → seed0 | negative | 166045 | -900 | [MP4](../results/seaquest-switching-videos/seed1-to-seed0-negative-166045.mp4) |
| seed1 → seed0 | positive | 166071 | +480 | [MP4](../results/seaquest-switching-videos/seed1-to-seed0-positive-166071.mp4) |
| seed1 → seed2 | negative | 166009 | -60 | [MP4](../results/seaquest-switching-videos/seed1-to-seed2-negative-166009.mp4) |
| seed1 → seed2 | positive | 166011 | +140 | [MP4](../results/seaquest-switching-videos/seed1-to-seed2-positive-166011.mp4) |
| seed2 → seed0 | negative | 167032 | -840 | [MP4](../results/seaquest-switching-videos/seed2-to-seed0-negative-167032.mp4) |
| seed2 → seed0 | positive | 167006 | +220 | [MP4](../results/seaquest-switching-videos/seed2-to-seed0-positive-167006.mp4) |
| seed2 → seed1 | negative | 167053 | -180 | [MP4](../results/seaquest-switching-videos/seed2-to-seed1-negative-167053.mp4) |
| seed2 → seed1 | positive | 167099 | +160 | [MP4](../results/seaquest-switching-videos/seed2-to-seed1-positive-167099.mp4) |

The [example index](../data/seaquest-switching-final/examples.json) records selection cohorts, hashes and replay counts. Videos remain local outside Git.

## Reproduction

[Protocol](seaquest-switching-protocol.md) · [Frozen plan](../configs/seaquest-switching-final-plan.json) · [Statistics](../data/seaquest-switching-final/statistics.json) · [Episode results](../data/seaquest-switching-final/episodes.jsonl) · [Paired results](../data/seaquest-switching-final/paired.jsonl) · [Source-state bank](../data/seaquest-switching-final/bank.jsonl) · [Independent trace audit](../data/seaquest-switching-final/trace-audit.json)

```sh
python -m switching.seaquest_study_analysis \
  --source data/seaquest-switching-final \
  --output results/seaquest-switching-reproduced
python scripts/report-seaquest-study.py
```

Portable analysis verifies hashes and recomputes statistics without replaying the emulator. Full collection requires the local licensed Seaquest ROM, three selected checkpoints and original-dependency Linux image: `python -m switching.seaquest_study execute --plan configs/seaquest-switching-final-plan.json --output results/seaquest-switching-final`. The output directory must be new. Large raw traces and snapshots remain local outside Git. Cite the pretrained repository with the supplied [`gogianu2022agents` entry](citation.bib).
