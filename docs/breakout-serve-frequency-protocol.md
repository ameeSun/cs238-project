# Periodic switching with controlled serve handling

Test whether periodic sharing of control affects full-game return after removing the known serve-handling difference. The seed-0 and seed-2 modern DQN checkpoints are independently trained policies with similar observed active-play performance; statistical equivalence was not established. No new training is performed.

The fresh active-state continuation study estimated a seed-0 advantage of 6.11 points, 95% interval [0.48,11.75], over 1,000 decisions with automatic serving. Those continuation returns are not full-game baselines and are not reused as such. This experiment collects fresh **full-game solo baselines** under exactly the same serving rule as its switching conditions.

## Serving, switching, and full-game horizon

Reuse the equivalence study's `serve_action`: before every decision, if Breakout RAM byte 101 is zero, request FIRE instead of querying a policy. Otherwise use the designated frozen network with upstream epsilon .001. Forced FIRE consumes an ordinary decision and up to four emulator frames, earns ordinary unclipped reward, and consumes no exploration RNG draw. Apply the rule from reset through every life loss in every solo, copy-control, and switching episode. There are no free restart actions, stack resets, life-loss resets, or clock resets.

One environment and four-frame observation stack are shared by the policies. Periodic schedules use K=1,10,100,1000 **agent decisions, including forced FIRE decisions**. Controller assignment changes before decisions K,2K,... even if the common serve rule supplies that decision's action. Both starting orientations are run for each K and episode seed. Log the assigned controller, whether its policy was queried, the preceding ball RAM value, requested action, reward, lives, frames, observation hash, and termination reason. Retain the original sticky-action probability .25, action repetition 4, minimal action mapping, preprocessing, ROM identity, and 108,000-emulator-frame limit.

Use the existing runner and schedule implementation with a serving-policy adapter and augmented environment/sink. The adapter changes only action selection when ball RAM indicates absence; it does not change the environment transition or handoff mechanics. Hash the complete evaluation source inventory, exact configuration, manifest, validated environment, and this protocol before each phase. Local hash freezing is not an external preregistration.

## Fixed cohorts and controls

- Pilot: environment seeds 69000–69001, both solos, identical-copy alternation for each agent at K=1 and 1000, and all four different-policy K conditions with balanced starts: **28 full episodes**. Require all eight copy episodes to match uninterrupted solo action/observation/reward/life/frame/termination trajectories exactly. Confirm that at least one K=1000 copy episode per agent actually reaches a handoff.
- Primary: environment seeds 70000–70099, both solos and all four periodic conditions with balanced starts: **1,000 full episodes**. The 100 matched seed blocks contain ten episodes each. Pilot and all previous study seeds are excluded.

Exploration and schedule seeds are environment seed +1,000,000 and +2,000,000. Reset the same exploration stream for every condition/orientation on a given seed. No condition, seed, or episode count is selected from pilot mean returns or switching effects. Pilot checks runtime, resource use, implementation, and controls. Its outcomes are excluded from primary inference. The fixed primary count follows the earlier full-game frequency study for direct precision/context comparability, not an equivalence-power claim. No optional extension or outcome-based replacement is allowed.

The pilot caps are 900 seconds and 1 GiB of traces; primary caps are four hours and 12 GiB. Benchmark before the primary freeze and retain the runtime projection. A cap, incomplete grid, or integrity/control failure blocks primary inference. Counts and margins are not relaxed to obtain a result.

## Analysis and interpretation

For every K and seed, average the two starting orientations. Subtract each solo return and the descriptive mean of the two solo returns on that same seed. Use the existing paired seed-block bootstrap, with 20,000 replicates, seed 2026, pointwise 95% intervals, and Bonferroni-adjusted intervals for the fixed **12-contrast family** (four K × three references). Pairs of starting orientations remain together; no episode is treated as an additional independent seed block. Report solo means and switching curves with pointwise clustered uncertainty, and supply adjusted contrast tables for inference.

An adjusted negative interval relative to both solo agents supports a switching disadvantage at that schedule under this serving protocol. Against the descriptive solo mean alone, the conclusion is relative to a reference, not an exact causal counterfactual. Report whether bounds exclude a separate practical loss of ten points, without interpreting a non-significant contrast as equivalence or absence of harm. Frequency trends are descriptive; no monotonic or selected between-K test is asserted.

The earlier unassisted full-game study's K=1 mean was higher, but its adjusted contrast interval included zero. Compare the new findings with that earlier observed pattern cautiously. This is not a factorial serve-rule interaction experiment: fresh seeds and a separately collected cohort mean that a change between studies is not a directly paired causal estimate of how much serving explains the old full-game result.

All inference concerns these two frozen policies and this game/protocol. It cannot establish memorization, broad policy-population effects, equivalence of full-game skill, or universal policy incompatibility. Cite the supplied `gogianu2022agents` bibliography entry.

## Execution and artifacts

Use `python -m switching.serve_frequency freeze/run/reproduce/plot`. Freeze and run the pilot, export its audited evidence, then freeze and run the prewritten primary config with that evidence. Preserve run status, checkpoints/ROM/dependency identities, code/config hashes, raw traces, episode-level outcomes, adjusted contrasts, a frequency figure, and a checksum-verified portable analysis bundle. Raw ROMs, binary checkpoints, and traces remain outside Git. Numerical reproduction recomputes tables but does not repeat the original full-trace audit.
