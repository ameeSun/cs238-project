# Fresh matched-state recovery results

This experiment tests recovery of the same incoming Breakout ball after restoring exactly matched states. It does not test full-game return or establish equal policy skill.

## Primary result

**Higher recovery under K=1 than under both solo policies was not established.** The prespecified claim requires both paired contrasts to have strictly positive family-adjusted intervals and nondegenerate data. See the estimates below; an inconclusive result is not evidence of equivalence.

| Primary contrast | Recovery difference, percentage points [adjusted interval] |
|---|---:|
| K=1 (starting-order average) − Seed 0 solo | -3.50 [-7.25, +0.00] |
| K=1 (starting-order average) − Seed 2 solo | +4.50 [-0.25, +9.50] |

The two contrasts use two-sided 97.5% individual bootstrap intervals, giving a Bonferroni 95% family for these two comparisons. Resampling is stratified by source policy, with equal weight for each source distribution and all branches of a source episode kept together. There are 20,000 bootstrap repetitions. Constant-sample degeneracy is reported in the machine-readable results and is not interpreted as population certainty.

## Cohort and branch outcomes

| Source | Attempted episodes | Eligible first approaches | Eligibility |
|---|---:|---:|---:|
| seed0 | 100 | 100 | 100.0% |
| seed2 | 100 | 100 | 100.0% |

Of 200 saved states, 109 have initial horizontal gap >24 pixels and 91 have gap ≤24. Candidate paddle-pixel failures: 0. Only one state is selected per source episode, using the first qualifying descending crossing of y=140 between decisions 250 and 1000. Fresh source seeds are 120000–120099 and 121000–121099. Ineligible attempts were retained and not replaced.

| Branch | Observed recovery | Mean 200-decision return | Unresolved at 100 | Handoff before resolution | Handoff during continuation |
|---|---:|---:|---:|---:|---:|
| K=1, seed 0 starts | 93.00% | 5.95 | 0 | 200/200 | 200/200 |
| K=1, seed 2 starts | 92.00% | 6.00 | 0 | 200/200 | 200/200 |
| K=100, seed 0 starts | 96.00% | 5.82 | 0 | 0/200 | 200/200 |
| K=100, seed 2 starts | 88.00% | 5.97 | 0 | 0/200 | 200/200 |
| Seed 0 solo | 96.00% | 5.99 | 0 | 0/200 | 0/200 |
| Seed 2 solo | 88.00% | 5.82 | 0 | 0/200 | 0/200 |

Branch rates and returns in this table pool eligible states descriptively. The primary contrasts give the two source distributions equal weight even if eligibility differs. Recovery is the first observed lower-court upward ball displacement before a miss or administrative endpoint at 100 decisions. Unresolved branches stay in the denominator as no observed recovery. All branches continue to 200 decisions or game over under the identical serve rule.

**K=100 exposure matters:** its first handoff is at zero-based continuation decision 100, after the 100-decision primary endpoint. Thus its primary endpoint is exactly that of the starting solo policy under identical randomness. The independent trace audit checks equality throughout that initial block. Its secondary 200-decision continuation can contain a handoff. This is a blocking reference, not a primary test of harm caused by a K=100 handoff. Actual exposure is reported above.

## Prespecified secondary descriptions

| State subset | States | Solo 0 recovery | Solo 2 recovery | K=1, average starts |
|---|---:|---:|---:|---:|
| seed0 | 100 | 95.00% | 86.00% | 91.00% |
| seed2 | 100 | 97.00% | 90.00% | 94.00% |
| large_gap | 109 | 94.50% | 86.24% | 89.91% |
| small_gap | 91 | 97.80% | 90.11% | 95.60% |

| Secondary return contrast | Points [pointwise 95% interval] |
|---|---:|
| K=1 − Seed 0 solo | -0.01 [-0.29, +0.27] |
| K=1 − Seed 2 solo | +0.16 [-0.13, +0.45] |

Gap-specific paired intervals are in `statistics.json`. These subgroup and reward analyses are secondary and do not replace the primary test. A short continuation reward difference does not establish a full-game advantage.

There were 0 states where K=1's starting-order average exceeded both solo outcomes, and 9 where it was below both. These are overlapping-policy paired observations, not independent votes or a separate significance test. The portable paired file identifies all states for follow-up; illustrative IDs are outcome-selected and must not be used to estimate an effect.

The observed recovery ordering places K=1 between the two solo policies. This does not support a general recovery advantage as an explanation for its earlier higher full-game mean. The evaluation distribution differs from full-game trajectories, so the experiment also cannot rule out benefits in other states or effects on later ball trajectories.

## Validation and limits

The independent pilot passed 8 identical-policy state controls. Each state compared six branches, giving 40 exact trajectory comparisons in total, including actual K=100 handoffs. Emulator restoration used the validated seeded-action replay that preserves sticky history, observation stacks, counters, and external randomness. All final branches verified exact indexed observation and native-state hashes before continuing. Runtime/checkpoint/ROM identities and hashes are recorded in the run metadata and locally frozen plans.

The independent [final trace audit](../data/breakout-recovery-final/trace-audit.json) reconciled all 1,200 branches, including 53,686 source-prefix decisions and 240,000 continuation decisions. Schedules, serve actions, episode clocks, first-approach outcomes, returns, life losses, and trace hashes agreed. The full Linux suite passed 85 tests, all 35 evaluation modules passed typechecking, and the portable numerical results reproduced byte for byte.

The policies remain two independently trained checkpoints with similar previously observed active-play performance; statistical skill equivalence was not established. These conclusions are conditional on the selected source policies, first-approach distribution, common serve handling, and operational recovery detector. Four-frame action repetition limits collision timing resolution. The fixed 200-attempt feasibility design may not resolve small recovery differences, and there was no outcome-dependent extension. The study does not establish memorization, training-state coverage, or population-wide policy compatibility.

## Reproduction

[Protocol](breakout-recovery-protocol.md) · [Figure](../data/breakout-recovery-final/recovery-results.png) · [Numerical results](../data/breakout-recovery-final/statistics.json) · [Paired outcomes](../data/breakout-recovery-final/paired.jsonl)

```sh
python -m switching.recovery_study analyze \
  --source data/breakout-recovery-final \
  --output results/breakout-recovery-reproduced

python scripts/report-recovery-study.py
```

Numerical reproduction verifies the portable files' hashes and recomputes the statistics. It does not repeat the emulator audit, which requires the local action traces, snapshots, ROM, checkpoints, and original-dependency Linux runtime. Collection used `configs/breakout-recovery-final-plan.json` and the separate pilot plan, frozen before source-state collection. Pretrained agents are cited using the supplied [`gogianu2022agents` entry](citation.bib).
