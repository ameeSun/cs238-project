# Fresh active-play continuation equivalence

This study tests whether the frozen modern-DQN seed-0 and seed-2 policies have mean continuation returns within **±10 points**, on the specific fresh active-state distribution below, under a common automatic-serve rule. It does not test equality of full-game skill or performance in all game situations. Earlier states and continuation outcomes are excluded from both pilot and final data.

## Margin and decision rule, fixed before the pilot

Ten points is an operational tolerance, materially smaller than the previously observed approximately 40-point launch-related handoff benefit. It is nevertheless about 23% of the earlier approximately 44-point post-launch mean, so it is a generous tolerance rather than a universally negligible difference. The new serve rule may change the return scale; the margin will not be redefined from new outcomes. Always report a stricter ±5-point sensitivity result and both absolute return means.

Primary difference: seed-0 minus seed-2 continuation return, paired within each restored state. The target population gives equal weight to source-policy strata. Construct a source-stratified source-episode percentile-bootstrap **95% interval**, using 20,000 replicates and seed 2026. Declare equivalence within ten points only if the entire interval lies strictly inside (−10,+10). A boundary touch does not pass. A 95% interval wholly above +10 or below −10 supports a difference beyond the margin; otherwise report inconclusive. Failure to pass equivalence alone is not proof of a relevant difference.

Conventional TOST with one-sided alpha .05 uses a 90% interval ([Lakens, 2017](https://doi.org/10.1177/1948550617697177)). This study deliberately uses a stricter 95% containment criterion with approximate bootstrap coverage; it does not claim an exact parametric TOST p-value. Retain a descriptive 90% interval without changing the primary rule. Report secondary source-specific differences with Bonferroni-adjusted 97.5% intervals for the two source strata. An aggregate result may conceal source-specific differences and cannot establish equivalence in each source distribution.

## Fresh independent states and common serve handling

Use the pinned upstream networks, checkpoint hashes, ROM identity, ALE settings, unclipped rewards, inference mode, and dependency versions already verified by the project. Epsilon remains .001, sticky probability .25, and each agent decision advances up to four emulator frames, within the original 108,000-frame cap. Preserve observation history throughout; do not reset on a life loss or intervention.

For each source episode, reset a fresh seeded environment and let its designated source policy control it under the same automatic-serve rule used in continuations. Before every decision, if the validated Breakout detector reports **ball RAM y=0**, request FIRE instead of querying the network. Otherwise use upstream epsilon-greedy inference. Each FIRE consumes one ordinary decision, advances the ordinary episode clock, and earns ordinary unclipped rewards. There are no free relaunch decisions and no extra horizon after a life loss. Forced FIRE does not consume an exploration draw. The rule is controller-independent and may fire during the short interval following a lost life; it continues until RAM no longer indicates absence.

Collect exactly one state per source episode: the first state at or after decision **250**, and no later than **500**, meeting the existing validated active-ball classifier (currently visible ball at the RAM-predicted position, and at least two distinct visible positions within the preceding eight decisions). Recent reward is recorded, not used for selection. This is an early active-play distribution from **serve-assisted source trajectories**, not the original unassisted on-policy distribution or an arbitrary sample of training states.

If the episode terminates or no state qualifies by decision 500, retain the attempt and exclusion reason, with no replacement. Report eligibility by source, selection decisions, prefix scores, lives, and recent-reward categories. Use separate environment seeds for every episode, including across source policies, with exploration seed = environment seed + 1,000,000. Finish and hash the complete bank before any continuation outcomes are evaluated.

Save complete trusted-local evaluation recipes using the validated seeded action-replay restoration. Restore the same emulator/sticky-action state, observation stack, episode counters, and Python/NumPy/Torch randomness before either continuation. Each controller plays for **1,000 decisions or termination**, with the automatic-serve rule active throughout. Include all continuation rewards, including forced FIRE rewards, within that same horizon. The first two eligible episodes per source receive an additional identical seed-0-copy branch; its complete trajectory must match seed 0 exactly.

## Pilot-only sample-size rule and resource bounds

Pilot: 20 fixed episodes per source, environment seeds 59000–59019 and 59100–59119. Pilot results are excluded from final inference. Use only source-specific paired variances, eligibility, validation status, and runtime for planning; do not inspect or adapt to pilot mean differences.

Let `pilot_SD = sqrt((variance_source0 + variance_source2)/2)`. A normal approximation to 80% probability of containing the true zero difference within a 95% interval inside ±10 gives `target = ceil(((1.959964 + 1.281552) * pilot_SD / 10)^2)`. Divide by observed pilot eligibility, round attempts up to a multiple of 20, and bound the final total to **200–600 attempts**, evenly split by source. Report whether the upper cap limits the target. This is approximate planning under a true zero difference, not a promise of power or equivalence. Strong nonzero effects or pilot variance uncertainty can prevent containment.

Final episodes use contiguous seeds starting at 60000 for seed 0 and 61000 for seed 2, with the count fixed from that rule **before** collecting final states. No interim outcome inspection, sequential extension, optional stopping, or outcome-based sample replacement. If runtime/storage validation fails, mark collection incomplete and withhold final inference. Primary bank collection is capped at 900 seconds; continuation evaluation at 3,600 seconds and 3 GiB of trace storage. Ineligible episodes can reduce the realized sample; retain all fixed attempts and report the resulting conditional estimand.

The protocol, exact config, relevant dependency/ROM validation files, checkpoint manifest, and all evaluation source files are hash-frozen locally before each phase. The primary freeze additionally includes the audited pilot variance-planning evidence. This is local prospective freezing, not an independently registered protocol. Any implementation defect discovered in the pilot is documented and resolved before a new primary freeze.

## Verification and reproduction

Record all requested actions, forced-serve flags, observations, rewards, lives, episode frames, and termination reasons. An independent streaming audit verifies exact attempt coverage, active-state eligibility, complete bank-before-continuation timing, identical paired starting identities, decision/reward bookkeeping, horizon termination, copy assignment, complete traces, and hashes. Numerical reproduction from the portable bundle recomputes inference without rerunning ALE. Full state recipes and raw traces remain local; ROMs and checkpoint binaries remain excluded from Git.

```sh
python -m switching.equivalence_study freeze --config configs/breakout-equivalence-pilot.json \
  --output configs/breakout-equivalence-pilot-plan.json
python -m switching.equivalence_study run --plan configs/breakout-equivalence-pilot-plan.json \
  --output results/breakout-equivalence-pilot
```

Generate the final count from the audited pilot planning file, write the final config, freeze it with the same `freeze` command, and run it into a fresh directory. Final commands and exact realized counts will be retained in the result report. Cite the supplied [`gogianu2022agents` entry](citation.bib) for pretrained policies and upstream components.
