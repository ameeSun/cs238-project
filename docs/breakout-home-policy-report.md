# Do policies perform better on their own states?

**The existing data do not establish a mutual home-policy advantage.** Unadjusted estimates are asymmetric, launch status explains an important part of that asymmetry, and the overlap after matching game progress is too small for reliable inference.

This is an exploratory reanalysis of the completed, prospectively collected [controlled launch study](breakout-controlled-launch-report.md). No new policies were trained and no new continuation outcomes were selected. Unlike that study's primary comparisons, the home-policy estimand and progress matching were defined after observing the original results.

## Estimand and matrix

For each source policy, use its independently generated episode trajectories at decision 1,000. Both controllers continue from the same saved evaluation state for up to 1,000 decisions or termination, with restored emulator state, shared frame stack, counters, and external RNG states. Returns are unclipped.

Here, the state distribution is specifically conditional on surviving to decision 1,000 **and being classified** by the launch-context detector. It is not the entire on-policy visitation distribution or a distribution of training states. Seed 0 contributes 100 classified states; seed 2 contributes 94 from 100 attempted episodes (two ended early and four surviving states were ambiguous).

Define `V[source, controller]` as mean continuation reward. Positive `home advantage = V[source, source] − V[source, other]` favors the source policy. This reverses the sign of the earlier handoff-effect convention.

| Source of saved states | Seed 0 controls | Seed 2 controls | Home advantage | Adjusted interval |
| --- | ---: | ---: | ---: | --- |
| Seed 0, n=100 | 18.38 | 52.66 | −34.28 | [−48.36, −17.68] |
| Seed 2, n=94 | 118.72 | 139.60 | +20.87 | [−22.24, +63.78] |

These diagonal-minus-off-diagonal differences do not support the proposed pattern of both agents reliably outperforming the other on their own states. Seed 0 is worse on its own state distribution; seed 2's advantage is uncertain. Comparing matrix entries across source rows also mixes different state difficulty and remaining episode length, so those comparisons cannot establish relative ability.

Intervals bootstrap **paired within-state return differences by source episode**, with 20,000 repetitions, seed 2026, and Bonferroni adjustment across 18 contrasts: ten marginal/category/common-launch contrasts, six shared-stratum contrasts, and two standardized contrasts. Missing and non-estimable intervals remain visible. These are exploratory intervals; adjustment within this analysis does not erase the broader post-hoc selection of the analysis.

## Launch-status control

| Source | State category | States | Home advantage | Adjusted interval |
| --- | --- | ---: | ---: | --- |
| Seed 0 | Waiting to launch | 82 | −40.45 | [−47.89, −34.07] |
| Seed 0 | Moving, no reward in preceding 10 decisions | 13 | −18.23 | [−83.48, +56.74] |
| Seed 0 | Moving, recent reward | 5 | +25.20 | [−169.60, +188.60] |
| Seed 2 | Waiting to launch | 1 | 0.00 | Insufficient episodes |
| Seed 2 | Moving, no recent reward | 53 | +32.96 | [−26.67, +89.83] |
| Seed 2 | Moving, recent reward | 40 | +5.38 | [−60.63, +71.31] |

After a common launch from the same 82 seed-0 waiting states, seed 0's home advantage is +3.20 [−8.68, +18.65]. That distribution was created by an intervention; it must not be relabeled a natural seed-0 state distribution. The original prespecified paired reduction in handoff advantage remains +43.65 points with its original ten-comparison interval [+30.55, +58.94]. The new intervals differ slightly because this exploratory analysis uses a larger comparison family and the opposite effect sign.

Thus the unadjusted seed-0 disadvantage should not be interpreted as broad failure on its own gameplay states, nor should seed-2 states' higher absolute returns be interpreted as evidence of general state-distribution specialization.

## Game-progress overlap

Match on **launch category × accumulated score band × exact lives remaining**. Score bands are <25, 25–49, 50–99, and 100+, retaining the earlier exploratory thresholds. Matching uses only pre-continuation metadata. Both policies' continuations from every state are retained; strata without both sources are excluded only from the standardized descriptive comparison.

| Shared stratum | Seed-0 states | Seed-2 states |
| --- | ---: | ---: |
| Moving without recent reward, score 50–99, 4 lives | 1 | 3 |
| Moving with recent reward, score 25–49, 4 lives | 1 | 10 |
| Moving with recent reward, score 25–49, 5 lives | 1 | 1 |

There are **no shared waiting-state strata**, and no shared stratum has at least ten episodes from both sources. Only three seed-0 episodes overlap at all. This is a lack of support for matching, not a reason to drop the launch/progress controls or to extrapolate into missing cells.

For completeness, common stratum weights proportional to the smaller source count produce descriptive home advantages of +174.00 for seed 0 and +37.14 for seed 2. Each of the three strata has equal weight here. These positive numbers depend on just three seed-0 episodes; no aggregate interval or inferential home-advantage claim is reported. Matching is coarse and still leaves differences in ball position/velocity, paddle position, brick layout, and trajectory history.

## What would strengthen the test?

A fresh, prospectively specified collection should seek **adequate overlap**, rather than only more fixed-time waiting states. A practical next design is to save at the first entry into a fixed active-play progress category, separately for each source policy, with score band, lives, recent reward, and a decision window fixed in advance. Report the fraction of source episodes reaching each category and cap attempts without relaxing criteria. Save at most one primary state per episode/category, or retain episode clusters if collecting several. Collect the bank before evaluating continuations, and compare both controllers from every saved state.

Natural source trajectories preserve the observational home-policy question. Forcing a common launch is a useful separate control with a different intervened state distribution. Even a well-supported matched analysis would support conditional state-dependent performance, not prove that either policy encountered those states during training or memorized its own trajectories. Solo-score equivalence has also not been established for these checkpoints.

## Reproduction

```sh
python3 -m switching.home_analysis --bundle data/breakout-controlled-launch \
  --output data/breakout-home-analysis
```

The command verifies all six source-bundle checksums, validates complete paired outcomes and their source identities, and recomputes [the machine-readable report](../data/breakout-home-analysis/home-report.json). It does not rerun ALE; the underlying continuations already passed the controlled study's complete replay audit and 20 identical-policy controls. Cite the pretrained policies using the supplied [`gogianu2022agents` entry](citation.bib).
