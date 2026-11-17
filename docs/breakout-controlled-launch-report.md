# Controlled launch-state results

**A common launch substantially reduced the seed-0 → seed-2 handoff advantage on fresh waiting states. The proposed active-scoring disadvantage remains unconfirmed.** This provides independent support for a launch-handling contribution to the earlier switching benefit under the specified intervention. It does not establish a general switching penalty or a complete causal mediation mechanism.

## Prospective design and coverage

The protocol, category detector, source seeds, counts, horizon, common-launch rule, and ten-comparison family were committed in `5892245adc8975c3b577d1339e7dd1598ad3a2b9` before collecting new primary data. The [protocol](breakout-controlled-launch-protocol.md) and [frozen plan](../configs/breakout-launch-plan.json) retain the exact settings. No original exploratory source episodes were reused.

Run 100 source episodes per policy on seeds 50000–50099. At decision 1,000, classify and save each surviving state using actual ball RAM motion and a visible-pixel gate. Finish the entire bank before evaluating either policy's continuation. The bank completed at 17:34:32 UTC on November 17, 2026; continuation evaluation began at 17:34:34 UTC. Both phases recorded a clean repository at the frozen execution revision.

| Source | Attempted | Waiting to launch | Moving, no reward in preceding 10 decisions | Moving, recent reward | Ineligible | Ambiguous/unclassified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 0 | 100 | 82 | 13 | 5 | 0 | 0 |
| seed 2 | 100 | 1 | 53 | 40 | 2 | 4 |

This gives **194 classified natural-state comparisons**, plus **83 common-launch comparisons** in waiting states. Source-state distributions differ substantially, and the sparse cells are retained explicitly. No states were added to fill a favorable category.

Every natural comparison restores the complete source state and RNG before the source continuation and receiving-policy takeover. Waiting states additionally undergo one common FIRE sequence until the ball is visibly moving. Both policies then start from that identical post-launch state, with the shared observation stack and episode clock preserved. Each continuation receives up to another 1,000 decisions, stopping at termination. Launch-prefix rewards are recorded separately and excluded from continuation return. All 82 seed-0 launch interventions took two agent decisions; the one seed-2 intervention took three.

![Verified source-state and common-launch illustrations](../data/breakout-controlled-launch/illustrations/state-category-examples.png)

The illustrations use the lowest case ID within the stated source/category filters, followed by the same waiting state's common launch. Selection did not use continuation returns. [Selection evidence](../data/breakout-controlled-launch/illustrations/selection.json).

## Main launch-control result

Effects below are receiving-policy return minus source-policy return. The reduction is the natural effect minus the post-launch effect, computed within each original state before bootstrapping. Intervals are Bonferroni-adjusted across the ten prespecified comparisons, targeting approximately 95% family confidence using 20,000 source-episode bootstrap replicates and seed 2026.

| Seed-0 waiting states, n=82 | Mean effect | Adjusted interval |
| --- | ---: | ---: |
| Natural handoff to seed 2 | +40.45 | [+34.39, +47.32] |
| Handoff after a common launch | −3.20 | [−17.54, +8.10] |
| Paired reduction in handoff advantage | **+43.65** | **[+30.55, +58.94]** |

The positive reduction interval supports the prediction that common launch normalization reduces the original advantage. This inference uses the directly paired reduction, rather than reasoning from one interval excluding zero and another including zero. The residual post-launch interval does not establish equivalence or absence of a remaining effect.

The absolute continuation means help interpret the change:

| Controller | Natural waiting state | Shared post-launch state |
| --- | ---: | ---: |
| Seed 0 | 3.48 | 45.55 |
| Seed 2 | 43.93 | 42.35 |

Descriptively, the intervention chiefly improves seed 0's continuation return. It supplies both controllers with the same launch rather than changing their learned weights. These absolute changes are explanatory summaries; the prespecified interaction inference is the paired reduction above.

## Active-state results

| Direction | Context | States | Mean handoff effect | Adjusted interval |
| --- | --- | ---: | ---: | ---: |
| 0 → 2 | Moving without recent reward | 13 | +18.23 | [−50.85, +79.85] |
| 0 → 2 | Moving with recent reward | 5 | −25.20 | [−171.20, +161.40] |
| 2 → 0 | Moving without recent reward | 53 | −32.96 | [−85.94, +23.06] |
| 2 → 0 | Moving with recent reward | 40 | **−5.38** | **[−67.30, +55.65]** |

The earlier exploratory recent-scoring estimate of −62.47 points was a hypothesis-generating result. This new, prospectively classified active-scoring comparison does not establish a disadvantage: its interval allows substantial losses and gains, including losses of the earlier estimated magnitude. It does not prove the earlier pattern false, and the point estimate alone does not establish that the effect disappeared. The five-state seed-0 active-scoring cell is too sparse for a strong conclusion.

Only one seed-2 state was waiting to launch. Its natural effect was 0, post-launch effect −98, and reduction +98 points. No intervals are reported for that single state, and no directional normalization conclusion is drawn from it. All ten rows remain in the [machine-readable report](../data/breakout-controlled-launch/launch-report.json) and [CSV](../data/breakout-controlled-launch/summary.csv).

![Controlled category and common-launch effects](../data/breakout-controlled-launch/controlled-launch-effects.png)

## Validation and interpretation limits

All **20 identical-copy branches matched full source trajectories exactly**. The final audit verifies frozen checkpoint/environment identities, complete source-seed coverage, bank-before-outcomes ordering, category assignments, controller identities, common starting emulator/observation/exploration-RNG states, clock advancement, requested FIRE prefixes, complete horizons or termination, reward totals, and trace hashes. All 45 Linux tests pass, including durable state replay against untouched mixed-action trajectories and audit rejection of changed RNG, clock, or launch actions. Typechecking passes.

The waiting detector is independent of image stasis, using stable ball absence. Active categories require actual RAM motion and visible ball pixels. Detector validation used held-out development seeds and a pinned ROM; ambiguous primary states were left unclassified. The [detector validation](breakout-launch-detector-validation.json) and [pilot evidence](breakout-launch-pilot-validation.json) are preserved.

The strongest conclusion is that **relative controller performance changes substantially under launch normalization for these seed-0 waiting states**. This supports a launch-handling explanation for much of the earlier gain. The intervention also advances time and emulator randomness briefly, so it estimates the effect of this complete common-launch protocol rather than an isolated launch flag or a complete natural indirect effect. Categories themselves were not randomized. Neither agent equivalence nor generalization beyond these two pretrained policies, this ROM, and these time/horizon settings is established. No result demonstrates memorization or absence of states from training.

## Reproduction and report text

The state bank took 326.61 seconds and continuation evaluation 1,117.33 seconds. Native snapshots, action histories, observation stacks, counters, and external RNG states remain locally available under ignored results directories. The portable bundle includes all bank metadata, paired outcomes, settings, evaluation metadata, summary tables, and figures; ROMs, checkpoint binaries, and emulator state binaries are excluded from Git.

```sh
python3 -m switching launch-reproduce --bundle data/breakout-controlled-launch
```

This verifies checksums and recomputes all ten comparisons and within-state reductions exactly; it does not repeat the original emulator audit. Full replay and audit commands are in the [protocol](breakout-controlled-launch-protocol.md). Audit and summary-reproduction tooling was hardened without changing the frozen estimands, categories, sample counts, or bootstrap settings; the final numerical results match the original run.

Report-ready LaTeX: [earlier exploratory paragraph](report-exploratory-context.tex) and [new controlled-study paragraph](report-controlled-launch.tex). Cite the supplied [`gogianu2022agents` entry](citation.bib) for the pretrained policies and upstream evaluation components.
