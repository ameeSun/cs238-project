# Action disagreement and game-state handoff analysis

This is an exploratory follow-up to the completed Breakout study, designed after its main results were observed. It uses the existing seed-0 and seed-2 frozen modern DQN checkpoints. It does not retrain policies or replace the predeclared primary analysis.

**The main pattern is state-dependent disagreement, with much of the seed-0 → seed-2 gain associated with escaping stationary, zero-score behavior.** Conversely, seed-2 → seed-0 had its most negative exploratory estimates in states with recent scoring or higher prefix rewards. This does not establish a universal incompatibility cost or a confirmed causal mechanism.

## Results: action disagreement

Both checkpoints were evaluated on exactly the same observations. All **514,986 replayed decisions** matched their saved observation/reward/lives/frame/termination records. All **3,372 originally logged greedy-action observations** checked against the actual checkpoints matched. Replay covered 50 complete solo episodes and 200 source prefixes; 196 handoffs were eligible. Branch outcomes were audited against their original continuation traces rather than rerun as new experiments. Runtime was 391.89 seconds.

| Observation distribution | Source episodes | Sampled observations | Greedy disagreement | Pointwise 95% episode-bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| Full seed-0 solo trajectories | 25 | 2,697 | 87.47% | [81.78%, 91.23%] |
| Full seed-2 solo trajectories | 25 | 479 | 53.65% | [42.75%, 62.91%] |
| Seed-0 prefixes, before handoff | 100 | 1,000 | 95.60% | [93.40%, 97.60%] |
| Seed-2 prefixes, before handoff | 100 | 997 | 57.67% | [54.92%, 60.32%] |
| At seed-0 → seed-2 handoffs | 100 | 100 | 93.00% | [88.00%, 98.00%] |
| At seed-2 → seed-0 handoffs | 96 | 96 | 50.00% | [39.58%, 60.42%] |

The full-solo rates above weight sampled observations equally, so long trajectories contribute more. Weighting each solo episode equally gives **82.16%** disagreement on seed-0 trajectories and **57.36%** on seed-2 trajectories. The qualitative asymmetry remains. At 79 of the 100 seed-0 handoff states, seed 0 preferred RIGHT while seed 2 preferred LEFT.

High disagreement does not by itself indicate harmful switching: the direction with 93% handoff disagreement was the direction with a clear overall gain in the original study.

![Greedy-action confusion counts on each source's solo observations](../data/breakout-state-analysis/action-disagreement.png)

## Results: which states help or hurt?

The table gives illustrative **predefined exploratory strata**, not a new confirmatory comparison family. All intervals are pointwise and unadjusted for the many correlated splits. Reported signs should generate hypotheses rather than overturn the original adjusted results. All observed strata, including sparse groups, are available in the [complete CSV](../data/breakout-state-analysis/summary.csv).

| Direction | State before handoff | Episodes | Mean handoff effect | Exploratory 95% interval |
| --- | --- | ---: | ---: | ---: |
| 0 → 2 | No reward in previous 100 decisions | 84 | +44.25 | [+38.43, +51.30] |
| 0 → 2 | Reward in previous 100 decisions | 16 | +19.31 | [−17.44, +58.38] |
| 0 → 2 | Oldest/newest stacked frames identical | 84 | +44.38 | [+38.86, +51.63] |
| 2 → 0 | Reward within previous 10 decisions | 32 | −62.47 | [−106.06, −16.06] |
| 2 → 0 | Last reward 10–99 decisions earlier | 63 | −7.24 | [−39.86, +24.18] |
| 2 → 0 | Prefix reward 50–99 points | 26 | −69.92 | [−122.69, −18.96] |
| 2 → 0 | Prefix reward 25–49 points | 70 | −8.73 | [−38.37, +20.63] |

The source policies reach very different states by decision 1,000: 94/100 seed-0 prefixes earned fewer than 25 points, versus 0/96 eligible seed-2 prefixes. Seed 0 retained all five lives in 85/100 cases; seed 2 did so in only 3/96. Thus, a fixed decision count does not align their game progress.

Agreement alone gives limited explanatory separation. Seed-2 → seed-0 effects averaged −34.71 points when the policies disagreed at the handoff (n=48; exploratory interval [−68.38, −1.33]) and −15.90 when they agreed (n=48; [−55.15, +23.84]). No formal interaction test was performed, so this is not proof that disagreement changes the effect. The seed-0 agreement group has only seven episodes and is too small for a strong comparison.

Within ten decisions, seed-0 → seed-2 lost a life in 0/100 continuations in either branch. Seed-2 → seed-0 lost a life in 2/96 source continuations and 4/96 handoff continuations; terminations were 0/96 and 1/96. These small counts do not establish an immediate-failure mechanism.

## Secondary trace check: stationary zero-score states

After seeing the stasis pattern, inspect the combined pre-handoff condition of **zero prefix reward and identical oldest/newest stacked frames**. This additional filter and trace check are explicitly post hoc and descriptive. It occurs in 77 seed-0 prefixes and zero eligible seed-2 prefixes. Illustrations below are the first episode IDs satisfying stated state filters, without choosing on handoff return.

| Outcome in these 77 seed-0 states | Seed 0 continues | Seed 2 takes over |
| --- | ---: | ---: |
| Requests FIRE within 100 decisions | 1/77 | 77/77 |
| Earns reward within 100 decisions | 1/77 | 77/77 |
| Mean continuation reward, up to 1,000 decisions | 2.23 | 45.66 |

All 77 paired differences were positive, with mean **+43.43 points**. These cases account for approximately 83% of the summed seed-0 → seed-2 advantage. Seed 2's median first requested FIRE was six decisions after takeover and median first reward was 37 decisions; both events were observed in all 77 branches. Under continued seed-0 control, FIRE/reward occurred within the full continuation in only 14/77 cases; medians among those 14 are not comparable uncensored latency estimates.

The illustrative seed-0 frame shows an intact brick wall, zero score, five lives, and a paddle at the right edge. Together with the requested-action/reward traces, this is consistent with delayed launch or escape from stationary behavior. FIRE is a requested action and can be affected by stickiness; it is not a direct measurement of the emulator's launch event. These exploratory observations alone do not establish the launch-delay explanation, memorization, or absence of states from training. The subsequent [prospective controlled launch-state study](breakout-controlled-launch-report.md) independently found a 43.65-point reduction in the seed-0 waiting-state advantage under common launch normalization; its active-scoring disadvantage remained inconclusive. This does not retroactively make the earlier subgroup intervals confirmatory.

| Stationary seed-0 source state | Recently scoring seed-2 source state |
| --- | --- |
| ![Seed-0 illustrative pre-handoff frame](../data/breakout-state-analysis/seed0-static.png) | ![Seed-2 illustrative pre-handoff frame](../data/breakout-state-analysis/seed2-recent-reward.png) |

[Behavior summary](../data/breakout-state-analysis/branch-behavior.json), [selected-state criteria](../data/breakout-state-analysis/examples.json), [seed-0 → seed-2 subgroup figure](../data/breakout-state-analysis/seed0-seed2-state-effects.png), and [seed-2 → seed-0 subgroup figure](../data/breakout-state-analysis/seed2-seed0-state-effects.png).

## Measurement and verification

Replay saved requested actions in the validated original-version Linux/ALE environment. Check each replayed decision against the recorded four-frame observation hash, reward, lives, frame counter, and termination. At every sampled observation, run both actual checkpoints in evaluation/inference mode and compare their greedy actions on the identical shared observation. Recomputed greedy actions must match the originally logged actions wherever available. Diagnostic inference does not choose the replayed actions.

There are two separate cohorts:

- Original solo calibration: all 25 episodes from each of seeds 0 and 2, sampled every 100 decisions. This covers full solo trajectories, including late-game observations. It does not use the later 500-episode-per-agent matching cohort.
- Paired handoffs: all 100 attempted source episodes in each direction, sampled every 100 prefix decisions, plus every eligible handoff observation at decision 1,000. These are the original same-state paired continuations with horizon 1,000, not individual switches from the later repeated-switching study.

Disagreement means different greedy requested actions, before sticky-action execution and without evaluation exploration. The requested-action mapping is 0=NOOP, 1=FIRE, 2=RIGHT, 3=LEFT. Report rates separately by the policy that generated the observations. Time-weighted rates count sampled observations equally; equal-episode rates first average within each episode. Resample whole source episodes for uncertainty. A disagreement rate describes the chosen state distribution, not an intrinsic constant of the two networks.

## State breakdown

Use only information available **before** the handoff:

- Lives remaining, reported by ALE.
- Reward earned during the source prefix, in fixed bands 0–24, 25–49, 50–99, and 100+.
- Positive versus zero reward over the preceding 100 decisions.
- Whether a life was lost over those preceding 100 decisions.
- Decisions since the last nonzero reward, in bands 0–9, 10–99, and 100+; an unrewarded prefix is capped at its length.
- Whether the policies choose the same greedy action at the handoff.
- Whether the oldest and newest grayscale frames in the shared stack are exactly equal. This is a literal image-stasis proxy; it does not identify ball position or prove that the game is awaiting a launch.

For each observed stratum and direction, report paired mean receiving-minus-source return, pointwise 95% source-episode bootstrap intervals, counts of gains/losses/ties, and life loss/termination within ten decisions in both branches. The settings use 5,000 bootstrap replicates, seed 2026. Flag strata with fewer than ten source episodes. Unobserved strata have no estimate. An episode ending on or before decision 1,000 is ineligible, and this eligibility is reported.

Intervals are exploratory and unadjusted across many correlated subgroups. Differences between subgroup estimates do not establish a mechanism or a formal interaction. State features may correlate with one another, source policy, and episode progress. Do not stratify on post-handoff rewards, life loss, or observations to explain the handoff effect. Greedy agreement at one decision does not imply agreement over the following 1,000 decisions.

## Reproduction

```sh
bash scripts/linux.sh analyze-handoff-states --output results/breakout-state-analysis
```

This requires the original ignored logs at `results/breakout-calibration` and `results/breakout-directional-v2`, the pinned checkpoints, and a licensed ROM. The command requires a new output directory. It audits the original runs and replays all selected episodes before reporting statistics. Plots are standalone PNG/PDF files; action samples, paired cases, and summary tables support numerical reanalysis.

```sh
python3 -m switching reproduce-handoff-states --bundle data/breakout-state-analysis
```

Summary reproduction verifies hashes and numerical agreement; it does not repeat the original emulator replay. The checkpoint provenance and repository-supplied `gogianu2022agents` citation are unchanged.

The secondary behavior check saves episode-level first requested FIRE/first reward events, including explicit missing-event censoring, in `branch-events.jsonl`. Those summaries are also numerically reproduced from the bundle. Original logs, ROMs, and checkpoint binaries remain excluded from Git.
