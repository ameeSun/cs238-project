# MsPacman shared control after a capability-equivalence assessment

## Question and provenance

Can shared control reduce full-game performance for independently trained DQN policies with comparable mean standalone returns under the same evaluation protocol? The fixed pair is MsPacman seeds 0 and 1, final step 50000000, from the existing manifest. No checkpoint replacement or training is allowed. Seed 2 is used only by the reused infrastructure controls and shared-input observer; it is never a performance controller in this study.

The pair was selected after seeing the earlier 25-episode-per-agent calibration and 20-block switching pilot. This is a new prospective follow-up, not a retrospective registration of that pilot. Both stages, the capability margin, sample sizes, seeds, contrasts and analysis implementation are locally frozen before any new assessment outcomes. Earlier episodes are excluded from all new effect estimates. A local freeze is not an external preregistration.

## Capability definition and margin

Capability means expected unclipped full-game return under the original modern-DQN evaluation protocol. It does not mean identical behavior, equal ability at every state, or equal training coverage. The operational equivalence margin is **±400 points**, 10% of a fixed **4000-point reference score**. The reference rounds the earlier calibration score scale (means 4151.6 and 4289.2); it is not recomputed using new outcomes. Ten percent is a declared practical tolerance, not a fact established by the data. A narrower tolerance might lead to a different conclusion. Do not widen this margin after collection.

Assessment uses **300 fresh common environment seeds**, 242000–242299, with one full solo game per policy: **600 episodes**. Resample paired seed blocks 100000 times with NumPy default_rng seed20261208. The gap is seed0 minus seed1. Require the entire two-sided **95% percentile-bootstrap interval strictly inside (-400,400)**. This is conservative relative to the conventional 90% interval criterion for two one-sided 5% equivalence tests; bootstrap coverage is approximate. Constant empirical differences are flagged inconclusive rather than accepted on a degenerate interval alone. An interval touching a margin does not pass. Failure is inconclusive unless an interval lies wholly beyond a margin; never equate failure to establish equivalence with proof of different capability.

Only earlier calibration differences were used for planning: paired SD1725.56 across25 seeds. At N300, a normal-approximation 95% half-width is195.3 points. If the old estimated gap -137.6 and variance held, passing would have roughly75% probability; neither precision nor success is guaranteed. The count is fixed even if results narrowly miss a margin. No interim effect inspection, optional extension or alternate pair selection is allowed.

Before confirmation, require complete assessment, an independent raw-trace audit, reproduced statistics and a passing equivalence gate. Otherwise stop the conditional experiment and report the failed/inconclusive gate. Do not substitute other agents or reuse the earlier switching pilot as confirmation.

## Independent switching confirmation

Conditional on passing, use exactly **100 fresh seed blocks**, 243000–243099. Each block contains solo0, solo1, periodic K1 and periodic K100: **400 full games**. Reverse initial pair order on odd block indices. Both schedules begin with the same member within each block, giving50 starts per member per schedule. Include every assigned game, even one ending before a handoff. Solos are reused across comparisons and are not independent repetitions for each contrast.

The primary family contains **five two-sided contrasts**:

1. K1 minus solo0.
2. K1 minus solo1.
3. K100 minus solo0.
4. K100 minus solo1.
5. K1 minus K100.

Use100000 common seed-block bootstrap draws with seed20261209 and Bonferroni alpha=.05/5 per contrast (99% marginal intervals, approximate95% family coverage). A schedule is supported as harmful relative to both constituents only if both corresponding upper bounds are below zero; beneficial only if both lower bounds are above zero. The direct frequency contrast determines whether K1 differs from K100. Zero-containing intervals are unresolved, not equivalence evidence. Report means, pointwise95% return intervals, final-solo gap, duration, reward rate, actual handoff exposure and frame caps. The confirmation solo gap is descriptive and cannot retroactively change eligibility, sample size or the capability margin. Report any discrepancy with assessment transparently. Separate assessment and confirmation inference families; make no pooled cross-family5% error claim.

## Environment, controls and integrity

Reuse the unchanged validated MsPacman runtime: Python3.9, Torch1.11, ALE0.7.4, original ALEModern, epsilon.001, four stacked84x84 grayscale frames, repeat4, sticky probability.25, unclipped rewards and108000 emulator-frame cap. Preserve one shared environment/stack/clock across handoffs. No automatic serving, FIRE reset or life-loss reset. Exploration seed is environment+1000000; schedule seed is environment+2000000. Checkpoint hashes, ROM identity, nine-action mapping, original repository revision and dependencies are recorded. Requested directions do not necessarily equal actual movement.

Before each stage run the existing12 identical-copy comparisons (K1/K100, both starting orders, all three candidates) and three fixed-action snapshot replays. Assessment control seeds start239200, confirmation239300; per candidate use base+10*index+attempt0,1,2, stopping at the first baseline surviving beyond decision200. Eligible controls run301 decisions or until game over. Require at least two K100 handoffs, exact trajectory digests and successful seed-action-replay-v1 restoration per ADR0004. Any mismatch blocks collection. Controls supply no performance samples.

Use two isolated worker processes and10-seed shards. Each stage has a3600-second cap and2GiB per-shard trace cap. Failure/cap means incomplete, not a complete-cohort estimate. Save every action/reward/observation hash/controller/life/frame/termination plus shared greedy observations every37 decisions. Independently reconcile all raw trajectories using scripts/audit-mspacman-pilot.py. Preserve all previous frozen studies and data.

The joint freeze pins both configurations, this protocol, the full evaluation/analysis source, relevant tests, the existing raw-trace auditor, manifest, environment probe and earlier calibration episodes used for planning. Confirmation records the exact assessment artifact hashes. Compact numerical results must reproduce independently; raw emulator auditing requires the local ignored trace files. ROMs, weights and large traces remain outside Git. Report results whether or not the gate passes.

## Interpretation

A passing gate supports equivalent mean standalone return only within this400-point tolerance and evaluation distribution. A confirmed switching loss would show that comparable standalone returns do not guarantee good shared-control performance for this pair. It would not establish memorization, training-state absence, equal local skills, or a general property of DQN. Three game-specific seed labels are not three shared agents across games. The selected pair and earlier Breakout/Seaquest studies are not independent population-level replications.

Cite the pretrained repository using the supplied gogianu2022agents entry in [citation.bib](citation.bib).
