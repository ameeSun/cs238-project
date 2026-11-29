# Fresh active-play equivalence study

**The completed fresh-state experiment does not establish equivalence within ±10 points.** Seed 0 averaged 76.43 continuation points and seed 2 averaged 70.32. Their paired difference was +6.11 points, with a 95% interval [0.48, 11.75]. The upper endpoint exceeds the prespecified +10 bound. This is inconclusive for the equivalence question: it also does not establish a difference greater than ten points.

## Fixed design

The [protocol](breakout-equivalence-protocol.md) and [primary local frozen plan](../configs/breakout-equivalence-final-plan.json) define a fresh, source-balanced active-state mixture. Both pretrained controllers continue from every identical saved evaluation state for up to 1,000 decisions, with unclipped rewards and the same automatic serve handling throughout. Every requested FIRE counts toward the horizon. No weights are updated.

The primary difference is seed 0 minus seed 2. Equivalence within the **±10-point operational tolerance** requires the entire paired 95% source-stratified bootstrap interval to lie strictly inside that margin. A stricter ±5-point sensitivity result is also retained. Ten points is approximately 23% of the earlier post-launch mean, so any conclusion is equivalence within a stated tolerance, not universal equality of skill. Source-specific results receive separate 97.5% intervals to expose potential cancellation in the pooled effect.

The earlier means of 45.55 and 42.35 are not reused in this inference. The fresh states, earlier selection time, and automatic relaunch during continuations define a different evaluation distribution and controller protocol.

## Independent pilot and count selection

The pilot used 20 fresh episodes per source, disjoint from primary seeds. All 40 yielded eligible active states, and the complete trajectory audit and four identical-copy controls passed. Paired standard deviations were 72.23 points for seed-0 source states and 57.11 for seed-2 source states, giving a planning SD of 65.11. The prespecified variance-only rule targeted 446 eligible states and rounded to **460 attempts, 230 per source**, without invoking the 600-attempt cap. Pilot mean differences were not used to select the count; pilot episodes are excluded from primary inference. [Planning evidence](breakout-equivalence-pilot-planning.json) and [portable pilot bundle](../data/breakout-equivalence-pilot/bundle.json).

Primary source episodes use independent environment seeds 60000–60229 and 61000–61229, with exploration seeds offset by 1,000,000. Source trajectories use the same automatic-serve rule as continuations. Save the first validated active-ball state between decisions 250 and 500, one per episode. The entire state bank was completed and hashed before evaluating continuations.

| Source | Attempts | Eligible moving states | Moving with recent reward | Moving without recent reward |
| --- | ---: | ---: | ---: | ---: |
| Seed 0 | 230 | 230 | 111 | 119 |
| Seed 2 | 230 | 230 | 95 | 135 |

State selection occurred at decisions 250–253 for seed 0 and 250–251 for seed 2. Mean accumulated rewards at selection were 7.75 and 7.36, respectively. Seed-0 states retained five/four/three lives in 139/88/3 episodes; seed-2 states in 160/68/2. These are descriptive pre-continuation characteristics, not separate equivalence tests or a claim that all underlying state variables are matched.

## Results and limits

| Evaluation distribution | States | Seed 0 mean | Seed 2 mean | Paired difference, seed 0 − seed 2 | Interval |
| --- | ---: | ---: | ---: | ---: | --- |
| Equal mixture of both source policies, primary | 460 | 76.43 | 70.32 | **+6.11** | **95% [0.48, 11.75]** |
| Seed-0 source states | 230 | 77.66 | 74.13 | +3.53 | 97.5% [−5.96, 13.13] |
| Seed-2 source states | 230 | 75.19 | 66.50 | +8.69 | 97.5% [0.02, 17.48] |

The primary 95% interval lies above zero, supporting a positive mean seed-0 advantage on this specified distribution. **A statistically positive difference can coexist with an inconclusive equivalence result:** the interval includes differences below and above the practically relevant +10 boundary. Neither source-specific interval is contained inside ±10. The stricter ±5 sensitivity check also remains inconclusive.

The descriptive 90% interval is [1.41, 10.85], so it also fails containment in ±10. Thus the conclusion is not solely a consequence of choosing the more conservative 95% rule. No cohort extension, margin adjustment, or optional stopping was used to obtain these results. The study finished with all 460 planned pairs; pilot outcomes remain excluded.

![Paired continuation intervals against the fixed equivalence margin](../data/breakout-equivalence-final/equivalence-intervals.png)

Both source-stratum point estimates favor seed 0; there is no reversal hidden by the aggregate mean in this run. This does not identify a learning mechanism or establish general superiority. Automatic serving deliberately removes an important source of seed 0's original waiting-state failure, so these results apply to **serve-assisted controllers**, not the unassisted policies under the original full-game protocol.

The data support a modest average seed-0 advantage after controlling serve handling, while leaving its practical size insufficiently resolved relative to the fixed ten-point tolerance. They cannot establish equal full-game skill, equivalence on every state category, or training-state specialization. A larger independent study could narrow uncertainty, but it would be a new study; the current sample is not extended after inspecting the result.

## Verification

All **four primary identical-copy controls matched complete trajectories exactly**. The completed streaming audit verified state-bank and paired-outcome coverage, active-state classification, starting emulator/observation/RNG/counter identities, correct forced FIRE actions, unclipped reward totals, decision horizons, copy assignment, and trace hashes. State-bank collection completed before any primary continuation began. Both phases used the [locally frozen plan](../configs/breakout-equivalence-final-plan.json), SHA-256 `48dee430f5dc6b61c26d56451b338e4f480a1ab42f67fa8a409437c018a4e01b`.

Recorded elapsed times were 204.15 seconds for state collection and 1,548.13 seconds for continuation evaluation. These are process-recorded elapsed values rather than total wall-clock session duration. All 60 Linux tests pass, and typechecking passes for 30 evaluation modules. Numerical reproduction checks the portable data hashes and recomputes the bootstrap statistics; it does not repeat the emulator audit.

## Reproduction

```sh
python -m switching.equivalence_study run \
  --plan configs/breakout-equivalence-final-plan.json \
  --output results/new-breakout-equivalence-final

python3 -m switching.equivalence_study reproduce \
  --output data/breakout-equivalence-final

python -m switching.equivalence_plot --bundle data/breakout-equivalence-final
```

The rollout and figure commands use the existing validated original-dependency Linux image; rollout additionally needs the local checkpoints and licensed ROM. Choose a new rollout output directory. Numerical reproduction requires only the Python standard library and the [portable bundle](../data/breakout-equivalence-final/bundle.json). Full recipes and raw traces remain under ignored results directories. Cite pretrained policies using the supplied [`gogianu2022agents` entry](citation.bib).
