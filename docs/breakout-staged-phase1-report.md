# Staged study: available-candidate solo calibration

**Phase 1 is complete for the three available modern-DQN policies; the requested five-policy cohort is still missing two independent runs. No multi-pair switching was launched.** This report is preliminary calibration, not final evidence of score equivalence or a completed five-policy experiment.

The [staged protocol](breakout-staged-protocol.md), [cohort declaration](../configs/breakout-staged-cohort.json), and [frozen Phase-1 plan](../configs/breakout-staged-phase1-plan.json) retain the design. The original checkpoint manifest and all previous experiment inputs remain unchanged. The [upstream repository](https://github.com/floringogianu/atari-agents#available-agents) reports three modern DQN seeds. Additional snapshots from those runs would not supply two additional independent agents. Mixing algorithms/protocols requires a separate explicit cohort decision.

## Solo returns under identical serving

Run 25 fresh full episodes per candidate on seeds 80000–80024, with the same automatic-serve rule, epsilon .001, original environment and frame cap, and unclipped rewards. All 75 solo episodes passed complete-trace and serve-rule audits. Confidence intervals are pointwise 95% episode-bootstrap intervals using 20,000 replicates, seed 2026.

| Policy | Independent training seed | Episodes | Mean return | 95% interval | Mean decisions per episode | Mean forced-serve decisions |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Seed 0 | 0 | 25 | 181.44 | [141.80, 221.64] | 1623.12 | 4.16 |
| Seed 1 | 1 | 25 | 196.72 | [156.80, 238.44] | 1666.32 | 2.64 |
| Seed 2 | 2 | 25 | 177.12 | [140.80, 215.52] | 1572.92 | 4.48 |

These estimates have substantial uncertainty. Similar means and overlapping confidence intervals do not establish equivalence; the point estimates also do not establish that seed 1 is superior. They come from a fresh, small calibration cohort, so they need not equal earlier larger-cohort estimates. No policy was dropped or pair selected from these outcomes.

## Launch behavior and basic characteristics

While the common serve rule overrides a decision, a read-only greedy proposal records what that policy would request on the current waiting observation. This does not consume exploration randomness or alter the actual FIRE action.

| Policy | Assisted waiting decisions observed | Greedy FIRE proposals | Conditional greedy FIRE fraction |
| --- | ---: | ---: | ---: |
| Seed 0 | 104 | 25 | 24.0% |
| Seed 1 | 66 | 54 | 81.8% |
| Seed 2 | 112 | 65 | 58.0% |

These are decision-weighted descriptive proportions on each policy's serve-assisted trajectories. The policies encounter different waiting observations, so the percentages are neither a matched launch test nor an estimate of unassisted waiting duration.

The separate unassisted probe uses a **single common initial waiting observation**, repeated under five emulator seeds per policy. After 30 NOOP decisions, give the policy up to 200 greedy decisions without automatic serving. Consecutive visible ball positions must confirm launch. All 15 initial observation tensors were identical; there are five stochastic episode replicates per policy, not five distinct tested state types.

| Policy | Confirmed launch within 200 greedy decisions | First FIRE | Confirmed movement |
| --- | ---: | --- | --- |
| Seed 0 | 0/5 | None observed | Censored in all five |
| Seed 1 | 5/5 | Decision 1 in every replicate | Decision 2 in every replicate |
| Seed 2 | 5/5 | Decision 1 in every replicate | Decision 2 in every replicate |

Seed 0 repeatedly requested NOOP in this stationary initial screen. This is another directly reproduced launch-handling failure at a specific observation, complementing the earlier right-wall loop. It does not prove failure in every waiting state or identify why training produced that preference. No launch time is imputed for the censored probes.

For policy-selected decisions (excluding forced serving), requested action proportions were:

| Policy | NOOP | FIRE | RIGHT | LEFT |
| --- | ---: | ---: | ---: | ---: |
| Seed 0 | 53.61% | 4.33% | 15.28% | 26.78% |
| Seed 1 | 2.01% | 51.79% | 12.28% | 33.92% |
| Seed 2 | 43.51% | 17.83% | 13.68% | 24.98% |

These are action-label frequencies, not an action-disagreement analysis on matched observations or proof of different action consequences. The full Phase-3 interpretation remains exploratory and deferred; it must account for state distribution and the effect of different actions in context.

## Verification and reproducibility

Three fresh identical-copy handoff controls passed, one per available policy, comparing 60 complete decisions across a handoff at decision 10. Controls and waiting probes use disjoint diagnostic seeds and are excluded from solo return estimates. Copies are never counted as independent policies. The run took 192.31 recorded elapsed seconds, including rollout and diagnostic work. All **71 Linux tests pass**, and typechecking passes for 33 modules.

The [portable results](../data/breakout-staged-phase1/bundle.json) preserve all 75 episode-level outcomes, means/intervals, diagnostic outcomes, checkpoint/environment identities, and the frozen plan. Numerical reproduction passed:

```sh
python3 -m switching.staged_study reproduce-phase1 --output data/breakout-staged-phase1
```

This recomputes solo statistics and verifies artifact checksums. It does not repeat emulator traces or regenerate the separate launch probes. The full local traces and control trajectories remain under ignored results directories. Cite pretrained checkpoints using the supplied [`gogianu2022agents` entry](citation.bib).

## What remains before Phase 2

The [review-only outline](../configs/breakout-staged-phase2-outline.json) specifies ten pairs × four intervals × 100 switching episodes = **4,000 switching episodes**, with 50 starts per agent for each pair/interval. An additional 500 fresh solo episodes on the same 100 seed blocks provide reusable references, giving **4,500 total**. Episode budgets do not double the switching count to run both orientations per seed.

The planner is tested to generate unique, balanced jobs for a complete five-policy roster, and to reject the currently incomplete roster. It is not an enabled multi-pair execution runner. The final cohort, complete Phase-1 evidence for all five policies, resource budget, and run-level controls/analysis must be frozen before large-scale execution.

The user selected obtaining two further compatible independent DQN runs. The [subsequent acquisition investigation](additional-dqn-source-research.md) checked the publisher's complete public release inventory and external first-party sources, but obtained no additional runs meeting the current cohort requirements. Availability of matching pretrained runs remains the blocker; the cohort preference is no longer pending. No additional-policy weight download, Phase-2 outcome collection, or Phase-3 correlation search has been performed. Skill-gap predictors, shared-observation disagreement/state diagnostics, shared-agent dependence, and a fresh confirmation holdout are addressed in the staged protocol.
