# Full-game switching with controlled serves

**The completed experiment does not establish a switching penalty or benefit at any tested frequency after adjustment for the twelve planned comparisons.** Fast switching retained the highest observed mean after serve handling was controlled, but its uncertainty includes both losses and gains. All 1,000 full episodes passed the trajectory and serve-rule audits.

This experiment follows the [serve-controlled switching protocol](breakout-serve-frequency-protocol.md), [fixed primary configuration](../configs/breakout-serve-frequency-final.json), and [locally frozen input plan](../configs/breakout-serve-frequency-final-plan.json). The two checkpoints are independently trained modern DQN policies with similar observed active-play performance; equivalence was not established by the previous continuation study.

## Fixed comparison

Run 100 fresh environment seeds (70000–70099) through seed 0 alone, seed 2 alone, and periodic switching at K=1,10,100,1000 with both starting orientations. This gives **1,000 full-game episodes in 100 matched seed blocks**. Average starting orientations before differencing against each solo and their descriptive mean. Bootstrap the paired seed blocks, retaining the fixed twelve-contrast adjustment family.

All conditions use the equivalence study's automatic-serve rule: request FIRE when ball RAM byte 101 is zero; otherwise query the assigned policy at epsilon .001. Every forced FIRE counts toward both the episode and switching clocks. Preserve the shared frame stack, sticky actions, unclipped rewards, and original frame cap. These are fresh full-game solo baselines, not the earlier 1,000-decision continuation means. All episodes ended through game over; the largest episode length was 10,376 emulator frames, so the 108,000-frame cap did not bind.

## Solo baselines and switching-frequency curve

| Solo controller | Full-game episodes | Mean return | Pointwise 95% interval |
| --- | ---: | ---: | --- |
| Seed 0 | 100 | 203.82 | [183.11, 224.62] |
| Seed 2 | 100 | 188.75 | [169.69, 208.38] |

The descriptive mean of the solo means is **196.285**. This is a reference, not an exact counterfactual for a mixed trajectory.

| K, decisions | Switching episodes | Mean return | Difference from descriptive solo mean | Twelve-contrast adjusted interval for difference |
| --- | ---: | ---: | ---: | --- |
| 1 | 200 | **215.38** | +19.095 | [−8.40, +46.99] |
| 10 | 200 | 211.28 | +14.995 | [−14.70, +44.40] |
| 100 | 200 | 168.22 | −28.065 | [−57.01, +0.61] |
| 1000 | 200 | 187.30 | −8.985 | [−33.92, +13.76] |

Starting orientations are averaged within each of the **100 seed blocks** before differencing and bootstrapping. The 200 switching episodes per K are not treated as 200 independent seed blocks. The top panel below shows pointwise clustered uncertainty for returns; the bottom panel and table show family-adjusted uncertainty for differences.

![Full-game switching curve with standardized serving](../data/breakout-serve-frequency-final/serve-controlled-frequency.png)

Comparisons with each individual solo are also required to interpret sharing control between agents of unestablished equivalence:

| K | Difference vs seed 0 | Adjusted interval | Difference vs seed 2 | Adjusted interval |
| --- | ---: | --- | ---: | --- |
| 1 | +11.56 | [−21.15, +45.44] | +26.63 | [−9.06, +61.55] |
| 10 | +7.46 | [−29.20, +44.67] | +22.53 | [−13.25, +58.25] |
| 100 | −35.60 | [−73.72, +2.15] | −20.53 | [−53.11, +11.62] |
| 1000 | −16.52 | [−49.69, +14.57] | −1.45 | [−31.54, +29.52] |

Every adjusted interval includes zero. Thus none of the twelve planned contrasts establishes a benefit or penalty. The K=100 point estimate is a possible loss worth further investigation, but its adjusted interval still includes zero. Its apparent separation in a plot of pointwise return intervals is not a replacement for the paired, adjusted contrast.

For the separate ten-point practical-loss threshold, the K=1 interval excludes a loss of ten points against the **descriptive solo mean**, but does not exclude such a loss against seed 0 individually. This narrower finding does not establish equivalence or generally harmless switching. Other schedules allow sizeable losses. The observed frequency curve is non-monotonic; no formal between-K or monotonic-trend conclusion was prespecified.

## Actual handoff coverage

All 200 episodes at each of K=1,10,100 reached at least one controller change. At K=1000, **195/200** reached a handoff; five ended earlier. Keep all five in the primary intention-to-schedule comparison rather than conditioning on post-treatment survival. Mean assigned controller changes per episode were 1667.19, 161.14, 14.97, and 1.03 across the four K values. A change during a forced FIRE is a scheduled controller change even though neither network chooses that action.

## Pilot and validation

The independent 28-episode pilot completed in 67.54 recorded elapsed seconds at 649.29 decisions/second. All eight identical-copy switching episodes reproduced solo trajectories exactly; both agents actually reached a K=1000 control handoff. The serving audit passed, including 135 forced decisions. Its approximate primary runtime projection was 2,411.99 seconds (40.2 minutes); two seeds give uncertain runtime estimates. The 100 primary seed blocks were fixed before pilot outcomes, and pilot outcomes are excluded from primary effects.

[Pilot evidence](breakout-serve-frequency-pilot-evidence.json) · [Portable pilot bundle](../data/breakout-serve-frequency-pilot/bundle.json). The 63-test Linux suite passed before the primary run. Full source/config/checkpoint/environment identities were frozen before the primary run; those inputs remained unchanged. The primary plan SHA-256 is `7cd8adb1b3cae30691aa1fe2b17a01c2c7824094ff722afab974aa1f0dcaddad`.

The primary run completed 1,610,446 decisions in 2,507.59 recorded elapsed seconds (41.8 minutes), using 2.13 GiB of raw traces. Its full-game audit verified the complete 1,000-episode grid, seed tuples, controller schedules, exact decision boundaries, checkpoint/environment identities, full return totals, and termination. The serve audit verified all 4,477 forced FIRE decisions and all policy-query/clock bookkeeping. Identical-copy controls were performed in the independent pilot, not added as extra primary outcomes. Final validation passed **65 Linux tests** and typechecking for 32 modules; the standalone verifier reproduced all twelve primary contrasts and all six return summaries exactly after canonical serialization.

## Interpretation limits

The earlier unassisted K=1 study had an observed advantage of +27.355 points relative to its descriptive solo mean, with adjusted interval [−0.71, +56.76]. The new controlled-serve K=1 estimate is +19.095 [−8.40, +46.99]. The higher fast-switching mean therefore **persists descriptively** after removing the known serve-handling failure, but neither study establishes a fast-switching benefit. The new experiment does not include a fresh unassisted arm, so subtracting these effects would not be a directly paired causal estimate of how much serving explains the earlier result.

There is no confirmed general penalty from frequent switching here, and no proof of no harm. The policies are not statistically equivalent, the estimates remain imprecise, and the lowest observed mean occurs at an intermediate K rather than the fastest switching. The conclusions concern two checkpoints in Breakout under this serve-assisted protocol. They do not establish memorization, absence of states from training, or effects across a population of trained agents.

## Reproduction

For post hoc movement, recovery, disagreement, and life-loss timing diagnostics on these same trajectories, see the [exploratory inspection](breakout-frequency-inspection.md). It does not change the primary estimates or their adjusted intervals.

```sh
python -m switching.serve_frequency run \
  --plan configs/breakout-serve-frequency-final-plan.json \
  --output results/new-breakout-serve-frequency-final

python3 -m switching.serve_frequency_reproduction \
  --bundle data/breakout-serve-frequency-final

python scripts/plot-serve-frequency.py \
  --bundle data/breakout-serve-frequency-final
```

Use the existing validated Linux image with the licensed ROM and frozen checkpoints for rollout. Numerical reproduction needs only the standard library and the [portable bundle](../data/breakout-serve-frequency-final/bundle.json); it checks file hashes and recomputes the contrasts and return summaries without repeating the emulator audit. The original frozen module's inline verifier successfully recomputes the primary contrasts but compares in-memory controller tuples with persisted JSON lists in its secondary-summary check. The corrected standalone verifier above compares canonical JSON representations, with no numerical tolerance or changed statistics. Separate tests ensure numeric or controller-order changes still fail. Neither the frozen evaluation code nor recorded results were changed to address this serialization issue.

The standalone presentation script makes the solo reference lines visually distinct without modifying the frozen evaluation module. Raw traces remain local and ignored by Git. [Machine-readable results](../data/breakout-serve-frequency-final/frequency-report.json) and [adjusted contrast CSV](../data/breakout-serve-frequency-final/summary.csv) are retained. Cite pretrained policies using the supplied [`gogianu2022agents` entry](citation.bib).
