# Full-game switching and score-matched handoff follow-up

Implementation and the real-ALE pilot are complete. The new 500-episode-per-agent calibration and final experiments have **not** been run. The earlier directional report remains unchanged. This follow-up was designed after that report and uses entirely new episode seeds.

The first pair is seed 0/seed 2, selected because its original solo calibration means were closest (174.88 and 180.32). Neither the pair choice nor the score-matching rule uses a search over handoff losses. The pair is not currently established as equivalent. All policies remain frozen modern DQN checkpoints from independent training runs.

## Stages and fixed samples

| Stage | Environment seeds | Conditions | Size |
| --- | --- | --- | ---: |
| Runtime/control pilot, completed | 40000–40001 | Solos, identical-copy alternation at K=1 and 1000, periodic switching at all four K with both starting orientations | 28 full episodes |
| Fresh solo matching | 41000–41499 | Seed 0 alone and seed 2 alone | 1,000 full episodes |
| Full-game primary evaluation | 42000–42099 | Both solos and periodic K=1,10,100,1000, both starting orientations | 1,000 full episodes |
| Matched-policy paired evaluation, only if matching succeeds | 43000–43099 | Both directions and both identical-copy paired controls | 400 source-episode attempts |

Exploration seeds add 1,000,000 and schedule seeds add 2,000,000 to environment seeds. Primary epsilon is 0.001. Preserve original sticky actions, shared observation history, unclipped rewards, and the 108,000-emulator-frame cap. Final evaluation never reuses pilot, matching, or earlier directional-study seeds. No optional extension or replacement of ineligible source episodes is planned.

## Matching rule

The prospective margin is **±17.5 Breakout points**, 10% of a fixed 175-point reference chosen using earlier calibration. Freeze this rule before the new calibration. Compute a paired seed-bootstrap interval for mean solo return(seed 0) minus mean solo return(seed 2), with 20,000 replicates, seed 2026, and alpha 0.05. Support equivalence within this score margin only when the entire interval falls strictly inside the margin. This is an approximate bootstrap interval criterion; it does not establish equal competence in every reached state.

Original calibration differences have SD 131.33 points and mean −5.44. A normal-approximation precision calculation, `(1.96 * 131.33 / (17.5 - 5.44))²`, gives approximately 456 episodes per agent. The fixed follow-up count is 500. This calculation is not an equivalence-power guarantee; matching can still fail. Failure means equivalence was not established, rather than proof of different skill. Do not relax the margin or add episodes after seeing the result.

The matching command requires the complete configured calibration cohort, correct checkpoint hashes, original environment validation, and the frozen rule. It rejects final data, substituted seed tuples, duplicate episodes, missing episodes, and changed weights. A failed match produces an empty selected-agent list, preventing the matched paired stage from being frozen.

## Full-game comparisons

Average the two starting orientations within each episode seed. For each K, compare that average return with A alone, B alone, and their descriptive mean on the same seed. Bootstrap these seed-level differences, rather than bootstrapping the conditions independently. The primary family contains **12 contrasts** (four K values × three references), with 20,000 replicates, seed 2026, pointwise 95% intervals, and Bonferroni-adjusted intervals targeting approximately 95% family confidence.

Negative contrasts against both individual solo agents support harmful shared control for this pair and schedule. A negative contrast against the descriptive solo mean alone is weaker evidence. The separate practical-loss threshold is 10 points, distinct from the 17.5-point matching margin. The 10-point target interval half-width is a planning target, not a guarantee or an adaptive stopping rule. Graphs show full-game returns and pointwise uncertainty; the contrast table supplies adjusted inference. Differences in the frequency curve are descriptive unless supported by predeclared comparisons; no formal monotonic-trend test is asserted.

If fresh matching succeeds, bind that independent evidence into a new full-game plan before any full-game outcomes are collected. If it fails, run exactly the same general full-game study without an equivalence claim. The pair, schedules, counts, and final seeds never change based on the matching result.

Random switching is supported as a secondary extension using `frequency-grid --include-random`. It requires its own fresh pilot, analysis settings declaring both schedule kinds, new final seeds, and a newly frozen plan. It yields 24 baseline contrasts and 1,800 full episodes at 100 seeds. It is excluded from the initial execution to prioritize periodic switching.

## Matched-policy paired comparisons

Only after equivalence is supported, freeze the prewritten paired configuration and its two-direction analysis. Use tau=H=1,000 decisions, the validated seeded-action restoration, and 100 attempts for each direction and copy control. Both directional effects get source-episode bootstrap intervals with Bonferroni adjustment for two directions. Copy traces must match exactly, and shared source continuations must agree across receiver/copy comparisons. Report eligibility. Losses would support incompatibility at this handoff time and horizon, conditional on reaching it; they do not establish memorization or identical state-specific ability.

## Pilot verification and resource limits

The pilot completed all 28 episodes in **125.13 seconds**, with **78,773 decisions** and **629.52 decisions/second**. All eight copy-control episodes matched uninterrupted trajectories exactly, including observations, requested actions, rewards, lives, frame counts, and termination. See the [portable benchmark](../data/breakout-frequency-pilot/benchmark.json). Pilot outcomes are diagnostics, not final effect estimates.

Extrapolating only the relevant pilot conditions projects approximately 3,698 seconds (62 minutes) and 3.64 billion trace bytes for the full-game primary evaluation. Two seeds give an uncertain runtime estimate. Its frozen cap is four hours and 8 GiB. Fresh matching has separate caps of four hours/8 GiB; the conditional paired stage has caps of two hours/4 GiB. The entire script therefore permits up to ten hours of evaluation and 20 GiB of raw traces, plus analysis time. A cap aborts with an incomplete run; partial data are not presented as complete results. Counts do not increase based on outcomes.

## Run and reproduce

The [follow-up preregistration](../configs/breakout-followup-preregistration.json) hashes configurations, rules, the existing validation/checkpoint manifest, and the execution script. The script verifies these hashes before collecting new data and requires a new `results/breakout-followup` directory. It uses the prepared offline Linux image and existing licensed ROM and checkpoints.

```sh
bash scripts/run-followup.sh --check-only
bash scripts/run-followup.sh
```

The first command checks the protocol and pilot prerequisites without starting collection. Full pilot traces must remain at `results/breakout-frequency-pilot`; portable pilot summaries alone cannot repeat the exact-copy audit. On a fresh checkout, rerun `configs/breakout-frequency-pilot.json` in the prepared Linux runtime before launching the follow-up.

It runs matching, conditionally freezes matched-policy plans, runs full-game switching, writes paired contrast CSV/JSON and frequency figures, and runs the conditional paired study. A failed match skips the paired stage and retains its negative matching outcome. A failed evaluation stops the script.

The analysis commands audit full traces against exact episode identities, decision boundaries, checksums, return totals, completion, checkpoint identities, and environment validation. Numerical results can subsequently be reproduced from their compact bundles without ROMs or checkpoints:

```sh
python3 -m switching reproduce-frequency --bundle results/breakout-followup/frequency-analysis
python3 -m switching reproduce-directional --bundle results/breakout-followup/paired-analysis
```

The second command applies only if matching succeeded. Summary reproduction verifies hashes and numerical agreement; it does not repeat full-trace audits. Raw traces, ROMs, and binary weights remain ignored by Git. The pretrained-agent citation remains the supplied `gogianu2022agents` entry in [citation.bib](citation.bib).
