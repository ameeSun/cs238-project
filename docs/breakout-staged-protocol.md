# Staged multi-policy evaluation

The requested design has three stages: solo characterization, a complete multi-pair switching comparison, and exploratory explanation. Do not launch the large switching study before establishing the candidate cohort and inspecting its standalone behavior. Keep all policies frozen and apply identical serve handling.

## Checkpoint availability and independence

The [upstream inventory](https://github.com/floringogianu/atari-agents#available-agents) supplies **three modern DQN training seeds**, not five. The three final checkpoints are already local. Additional checkpoints within those runs and identical copies do not add independent agents. HEAD checks of the corresponding seed-3 and seed-4 archive URLs returned HTTP 404; this is evidence about those specific URLs, not proof that no compatible runs exist elsewhere.

The requested five-policy cohort therefore remains incomplete. The [cohort declaration](../configs/breakout-staged-cohort.json) contains only verified candidate identities; there are no fictitious seed-3/4 agents. Two further independent matching DQN runs would preserve the primary question. Introducing M-DQN or a classic-protocol agent would require an explicitly separate broader design, because algorithm/training-protocol differences would confound the learned-policy comparison. User choice on cohort scope remains pending. No additional checkpoints are downloaded until needed.

## Phase 1: available-candidate solo calibration

Begin with **25 fresh full-game calibration episodes per available policy**, seeds 80000–80024, under the previously validated automatic-serve rule. This is 75 solo episodes for the current three candidates, not a completed five-policy stage. Epsilon .001, original preprocessing, sticky probability .25, frame repetition 4, original ROM and action mapping, unclipped rewards, inference mode, and the 108,000-frame cap remain fixed. All forced FIRE decisions count toward the episode clock and consume no exploration draw.

Report mean full-game returns with pointwise 95% episode-bootstrap intervals (20,000 replicates, seed 2026), episode length, forced-serve decision counts, conditional greedy FIRE preference on waiting observations, and policy-selected action frequencies. Twenty-five episodes give preliminary calibration, not high-precision final solo estimates or statistical equivalence. Final Phase-2 solo baselines will be fresh and separately collected.

When the common serve rule overrides a waiting-state decision, compute a read-only greedy proposal solely for characterization, without consuming RNG or changing the actual FIRE action. These proposals concern states visited under assistance; they do not directly estimate how long the unassisted policy would wait.

Add a separate, explicitly unassisted greedy diagnostic: common environment seeds 83000–83004, 30 initial NOOP decisions to form a stationary waiting observation, then up to 200 greedy decisions (epsilon zero), stopping when consecutive visible ball positions confirm movement. Log first requested FIRE, first confirmed movement, actions, censoring, and initial observation identity. Censored probes are not assigned a launch time of 200 or treated as completed serves. This controlled initial-state probe does not substitute for behavior in every later waiting state.

Verify one identical-copy handoff per available policy on independent seeds beginning at 82000, at decision 10 with 50 further decisions. Compare full action/observation/reward/life/frame/termination trajectories. Copies are controls and never enter the independent cohort. Hash-freeze the Phase-1 source inventory, config, cohort, manifest, and environment validation before running. Cap solo collection at 900 seconds and 2 GiB; keep probes/control traces separate. A failed control or incomplete solo grid blocks valid Phase-1 results.

Phase-1 returns do not automatically exclude weak agents or select favorable pairs. Record the full roster and uncertainty before deciding any cohort amendment, and freeze the final roster before Phase-2 outcomes. Equivalence is not required to test switching, but do not call similar means equivalent skill.

## Phase 2: exact episode accounting and balanced design

With five independent policies there are ten unordered pairs. For **each pair and K in {1,10,100,1000}, run 100 switching episodes total**, not 100 per starting orientation. Use 100 common fresh seed blocks, 85000–85099, with one episode per pair/K/seed. Deterministic parity of seed index + pair index + interval index selects the starting orientation; each pair/K has exactly 50 starts per policy.

This yields **10 × 4 × 100 = 4,000 switching episodes**. Separately collect **5 × 100 = 500 fresh solo episodes** on the same seed blocks, reusing each agent's solo outcome as the paired reference for every pair incident to that agent. Total Phase-2 rollouts: **4,500**, not 8,500 and not repeated solo runs for each pair. If the user chooses the three-policy cohort instead, that is a new explicitly declared design: three pairs, 1,200 switching episodes, and 300 solos.

The shared serve rule, original environment/epsilon, frame cap, and decision boundaries remain fixed. Forced FIRE also advances the switching clock. No policy/environment/stack reset occurs at handoff. Use separate exploration and schedule seeds offset by 1,000,000 and 2,000,000.

Compute switching-minus-each-solo and switching-minus-descriptive-solo-mean contrasts, retaining all pairs and all four K. The full five-policy family contains **120 contrasts**. Bootstrap complete common seed blocks jointly across the grid, preserving shared-agent and shared-environment dependence; apply the fixed Bonferroni denominator for the declared family. The descriptive solo mean remains a reference, not an exact causal counterfactual. Starting orientations are balanced across seeds, rather than averaged from two switching episodes within each seed. Do not reuse the old two-orientation-per-seed analysis unchanged.

The planner rejects incomplete cohorts, checkpoint copies, duplicate training runs, and missing Phase-1 coverage. Generated job lists are **review-only** until the final cohort, execution budget, run-level controls, and analysis are prospectively frozen. This implementation does not automatically launch Phase 2. The previous two-policy benchmark suggests several hours for 4,500 full games; five-policy runtime and variability must be reassessed from Phase 1 before setting execution limits.

## Phase 3: exploratory mechanisms and reserved confirmation

Preserve all pair results. Investigate standalone skill gaps, greedy action disagreement, and visitation mismatch as exploratory covariates. Use independent Phase-1 solo estimates for skill-gap predictors where possible; using the same Phase-2 solo returns both as a predictor and in the switching-loss baseline can create mathematical coupling. Skill estimates also have measurement uncertainty.

For comparable action-disagreement measurements, predefine a shared observation bank balanced by generating policy, serve status, and game progress, rather than choosing observations from the most favorable pair. Use the same fixed representation across policies for state-distribution comparisons. A visitation difference is not evidence that a state was absent from training. Relate exploratory findings to held-out continuation states before assigning a mechanism.

Ten pairs sharing five policies are dependent observations. Do not treat ten pairwise correlations as ten independent trained-agent samples or report ordinary correlation p-values as confirmatory evidence. Pair-level plots, agent identities, uncertainty, and leave-one-agent-out descriptive sensitivity can be useful, but five policies still provide limited population evidence.

Reserve fresh confirmation seeds beginning at 90000. Do not collect or inspect their outcomes until the specific selected hypothesis, state-selection rule, direction, K/horizon, effect threshold, analysis family, and sample size are frozen. An unplanned interesting pattern remains exploratory even if its unadjusted interval excludes zero.

## Commands

```sh
python3 -m switching.staged_study inventory --output data/breakout-staged-inventory.json
python3 -m switching.staged_study freeze-phase1 \
  --config configs/breakout-staged-phase1.json --output configs/breakout-staged-phase1-plan.json
python -m switching.staged_study phase1 --plan configs/breakout-staged-phase1-plan.json \
  --output results/breakout-staged-phase1
```

Use the validated Linux runtime and local licensed ROM for rollout. Numerical reproduction will use the portable Phase-1 bundle. The planned five-policy switching run remains gated on the missing independent policies and complete solo evidence. Cite the supplied `gogianu2022agents` bibliography entry for pretrained agents.
