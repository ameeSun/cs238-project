# Inspection of the completed Breakout switching trajectories

Fast switching has the highest observed mean return in this cohort, but these diagnostics do not establish why or confirm a performance benefit. They suggest more frequent corrective movement and modestly better recovery, rather than smoother paddle movement. These are exploratory associations on trajectories that diverge across conditions.

## Data and verification

We inspected all 1,000 completed standardized-serve episodes from the [primary frequency study](breakout-serve-frequency-report.md): 100 environment seeds (70000–70099), each solo policy, and both starting orders for each of K=1, 10, 100, and 1000. No new policy evaluation episodes or RL training were performed. Checkpoints, environment settings, shared observation history, exploration, and forced serves are those of the original study.

Recorded requested actions were replayed in the pinned Python 3.9 / PyTorch 1.11 / ALE 0.7.4 Linux runtime. All **1,610,446 decisions** reproduced their saved post-action observation hashes, rewards, lives, frame counters, and termination flags. Every episode's return and length also match the original portable episode results. A second full replay confirmed these trajectories while checking paddle coordinates. All episodes lost five lives and ended in game over; raw total life-loss count therefore cannot distinguish performance.

Ball position uses the project's existing ROM-validated RAM detector. Paddle position follows RAM72 minus 47 for the nominal left edge, as in [OCAtari's Breakout extractor](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/breakout.py); analysis clips its 16-pixel extent to the visible playfield [8,152). A naive min/max-red-pixel center check was unsuitable because the red ball and border contaminate that measurement. The final check instead requires the expected paddle pixels to be present: **71/71 frames** from the four illustrative clips passed. This is a limited visual check, not an independent random validation cohort. The initial debug counts remain labeled as such in the replay artifacts.

## What the trajectories show

| Condition | Mean return | Mean decisions | Paddle moving, % active decisions | Direction reversals / 100 active decisions | Large-gap approaches rebounding, % |
|---|---:|---:|---:|---:|---:|
| Seed 0 solo | 203.82 | 1593.17 | 43.96 | 4.07 | 88.83 |
| Seed 2 solo | 188.75 | 1620.26 | 38.63 | 2.39 | 89.84 |
| K=1 | 215.38 | 1668.19 | 48.83 | 5.31 | 90.17 |
| K=10 | 211.28 | 1617.06 | 43.36 | 3.45 | 89.25 |
| K=100 | 168.22 | 1548.59 | 42.34 | 3.45 | 89.34 |
| K=1000 | 187.30 | 1611.69 | 41.10 | 3.25 | 89.80 |

These summaries average the two starting orders within each environment seed. Rates are computed per episode before averaging. A direction reversal is an opposite nonzero RAM paddle displacement on consecutive active-ball decisions. It is a movement proxy, not a measure of overshooting an optimal interception point.

**The smoother-motion explanation is unsupported.** K=1 reverses more frequently than either solo agent, by 2.08 reversals per 100 active decisions relative to their descriptive average (pointwise 95% interval 1.84–2.32). The moving fraction is also higher by 7.54 percentage points (6.85–8.24). More movement could represent useful correction, unnecessary jitter, or both; these data do not distinguish them causally.

**There is a modest recovery association.** An approach starts when an active descending ball crosses screen y=140 from above. It ends at observed upward motion while still in the lower court, a life loss, or censoring. A large-gap approach has an initial horizontal ball-center/paddle-center separation greater than 24 pixels. This gap is not a projected landing error. K=1's rebound fraction is 0.84 percentage points above the descriptive solo average (0.08–1.59). Its episode duration is 61.47 decisions longer (7.84–114.94). These measures are related: surviving longer naturally produces more successful approaches. Differing ball speeds, progress, and approach difficulty are not matched, so the association does not demonstrate that one policy corrected the other's mistakes.

**Disagreement alone does not explain the frequency curve.** We queried both greedy policies on the same active observations every 50 decisions: 31,243 sampled observations in total. Raw action disagreement ranges from 53.24% to 55.25% across conditions. Grouping NOOP and FIRE into the same immediate paddle-movement category gives 42.65%–44.30%. K=1 and K=100 have almost identical sampled movement-disagreement rates (44.30% and 44.17%), despite different observed returns. Sampling is deterministic: at K=10 it lands on handoff boundaries, and at K=100 it samples phases 0 and 50. These percentages describe those sampled phases and are not unbiased measurements of all decision times. NOOP and FIRE are not assumed equivalent in launch states or future consequences.

## When life losses occur

We subsequently examined timing relative to scheduled handoffs, using exposure decisions as the denominator and excluding the initial block before the first handoff. This timing analysis was added during exploration.

| Schedule | First 10 decisions after handoff | Remaining decisions in subsequent blocks |
|---|---:|---:|
| K=100 | 128 / 29,829 = **4.29** losses per 1000 decisions | 858 / 259,888 = **3.30** |
| K=1000 | 5 / 2,050 = **2.44** | 582 / 120,833 = **4.82** |

The K=100 early-minus-later difference is 0.99 losses per 1000 decisions (pointwise interval 0.23–1.78). K=1000 shows the opposite association (difference −2.38; −4.31 to −0.13), based on only five early-window losses. These comparisons do not match states at the handoff, account for episode-age hazards, or include random-timing controls. An observed life loss can also lag the action that made the ball unrecoverable. Thus the K=100 pattern is a candidate explanation for its low mean, not a causal estimate. At K=1 or K=10 every post-handoff decision lies in such a window, so there is no corresponding later-window comparator.

## Interpretation and uncertainty

The strongest supported observation is that K=1 creates a different control pattern: more movement and more reversals, alongside slightly higher observed recovery and longer games. The data do **not** establish smoother control, reduced overshoot, state-dependent specialization, or mutual correction between the two policies. They also do not establish that action disagreement causes the return differences. The known launch-handling failure was already controlled by the common serve rule.

All diagnostic intervals are **pointwise, post hoc, and uncorrected for multiple comparisons**. We bootstrap 100 environment-seed blocks, retaining both starting orders and all within-episode observations/events together. Timing rates resample block-level loss counts and exposure before recomputing their ratio. The descriptive mean of the two solo policies is not an exact causal counterfactual. Diagnostic intervals cannot replace the original prespecified 12-contrast analysis: K=1's +19.10 return estimate versus that reference still has adjusted interval **[−8.40, 46.99]**. A confirmed fast-switching advantage and its mechanism remain unresolved.

To test the corrective-control hypothesis, a future intervention could branch from the exact same descending-ball states and compare each solo policy with K=1 under matched serve handling and randomness. That experiment has not been run as part of this inspection.

## Artifacts and reproduction

- [Diagnostic figure](../data/breakout-frequency-inspection/trajectory-diagnostics.png), [PDF](../data/breakout-frequency-inspection/trajectory-diagnostics.pdf), and [trajectory examples](../data/breakout-frequency-inspection/example-trajectories.png).
- [Emulator-frame contact sheet](../data/breakout-frequency-inspection/example-frames.png), [example selection](../data/breakout-frequency-inspection/examples.json), and four short GIFs in the same directory. Illustrations use the lower-median-return episode among seed-0-start episodes separately for K=1 and K=100, then the first large-gap rebound and first life loss whose approach starts at or after decision 100. Both selections happen to be environment seed 70060. They illustrate outcomes; they do not estimate causal effects.
- [Episode diagnostics](../data/breakout-frequency-inspection/episodes.jsonl), [numerical results](../data/breakout-frequency-inspection/report.json), [replay provenance](../data/breakout-frequency-inspection/replay.json), and [pixel check](../data/breakout-frequency-inspection/pixel-validation.json).
- [Exploratory settings](../configs/breakout-frequency-inspection.json), [replay implementation](../switching/frequency_inspection.py), and [analysis](../scripts/analyze-frequency-inspection.py).

With the existing checkpoints, ROM, raw logs, and compatible Linux image mounted at `/workspace`, reconstruct telemetry using `python -m switching.frequency_inspection`. Then run `python scripts/analyze-frequency-inspection.py` in an environment with the plot dependencies. Statistical summaries and the diagnostic figure can also be reproduced from the portable bundle alone:

```sh
.venv/bin/python scripts/analyze-frequency-inspection.py \
  --source data/breakout-frequency-inspection \
  --output results/breakout-frequency-inspection-reproduced
```

To reconstruct the illustrative clips in the compatible runtime:

```sh
python -m scripts.replay-frequency-examples \
  --examples data/breakout-frequency-inspection/examples.json \
  --output results/breakout-frequency-inspection/example-frames
```

Run `scripts/present-frequency-examples.py` with that frames directory, `--telemetry results/breakout-frequency-inspection-verified/telemetry`, and `--output data/breakout-frequency-inspection` to regenerate the GIFs and contact sheet. No raw ROM or checkpoint data are included in the portable artifacts. The pretrained agents are cited as `gogianu2022agents` in [the supplied bibliography](citation.bib).

Verification completed: 26 relevant unit tests passed, the replay module passed typechecking, the recorded replay-source hash matches the implementation, and the portable episode diagnostics and numerical report reproduced byte for byte without the emulator or checkpoints.
