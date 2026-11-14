# Frozen-policy Atari handoff evaluation

## Problem Statement

Researchers want to know whether approximately score-matched pretrained agents lose performance when they share control of the same Atari game, whether the directional handoff effect differs by source and receiving agent, and how switching frequency changes performance. Standalone scores cannot answer these questions: agents may reach different states, and a handoff may place a receiving agent in situations unlike its solo trajectories.

The project currently has no evaluation implementation, dependencies, checkpoints, or results. It needs reproducible experiments and validated state restoration before drawing scientific conclusions.

## Solution

Build a headless frozen-policy evaluation study using the modern DQN agents from atari-agents. Begin with Breakout, select approximately score-matched agents from distinct training runs, validate solo and switching evaluation, and compare paired continuations from identical saved states.

The primary outcome is the directional handoff effect at a handoff time of 1,000 agent decisions and a continuation horizon of 1,000 agent decisions, conditional on reaching the handoff time. Repeated-switching full-episode returns are secondary outcomes. Report effects, uncertainty, eligibility, failure cases, and limitations rather than assuming that handoffs must cause a loss.

A complete Breakout study satisfies the game scope. Seaquest and MsPacman are conditional extensions. Failure to identify suitable agents is a valid selection outcome and must be reported without forcing a match.

## User Stories

1. As a researcher, I want frozen policies with no new training, so that the study isolates evaluation-time interactions.
2. As a researcher, I want one selected checkpoint from each of three distinct modern DQN training seeds, so that independent agents represent distinct training runs.
3. As a researcher, I want checkpoint provenance and hashes, so that each evaluated agent can be identified exactly.
4. As an operator, I want to retrieve only necessary checkpoint artifacts, so that checkpoint exploration does not cause uncontrolled downloads.
5. As a researcher, I want calibration episodes separated from final evaluation episodes, so that selection does not use the data estimating final performance.
6. As a researcher, I want a predefined standalone score-matching criterion, so that agent similarity has an explicit meaning.
7. As a researcher, I want a separate practical switching-loss threshold, so that meaningful damage is distinguished from baseline matching and statistical uncertainty.
8. As a researcher, I want unsuitable candidates and failed matching attempts documented, so that selection decisions remain visible.
9. As an operator, I want a compatibility and rollout-speed pilot, so that experiment counts reflect the actual execution environment.
10. As an operator, I want explicit configurations for checkpoints, games, seeds, schedules, and outputs, so that runs can be reproduced without changing code.
11. As a researcher, I want solo evaluation with unclipped rewards, so that standalone game scores remain interpretable.
12. As a researcher, I want a shared environment and observation history across handoffs, so that switching changes the controller without restarting the game.
13. As a researcher, I want identical-policy handoff controls, so that implementation artifacts can be detected before substantive experiments.
14. As a researcher, I want single handoffs in both directions, so that directional compatibility can be measured.
15. As a researcher, I want periodic alternation at several decision intervals, so that sensitivity to switching frequency can be measured.
16. As a researcher, I want random switching with matched expected frequency, so that periodic timing can be investigated separately.
17. As a researcher, I want balanced starting controllers, so that schedule comparisons do not systematically favor one initial policy.
18. As a researcher, I want evaluation at epsilon 0.001 and a greedy diagnostic at epsilon zero, so that exploration-related behavior can be examined.
19. As a researcher, I want complete evaluation snapshots, so that both continuation branches start from the same state and randomness.
20. As a researcher, I want continuation return differences for each eligible source episode, so that a handoff can be compared with its source-policy continuation.
21. As a researcher, I want the handoff eligibility rate reported, so that conditional results are not mistaken for effects across all episodes.
22. As a researcher, I want post-handoff life loss and termination measurements, so that immediate failures can be distinguished from longer-term score changes.
23. As a researcher, I want action disagreement on common observations, so that behavioral differences between policies can be described.
24. As a researcher, I want visitation mismatch in a fixed shared representation, so that handoff observations can be compared with receiving-agent solo observations.
25. As an analyst, I want episode-level results and detailed event traces, so that aggregate figures can be audited.
26. As an analyst, I want confidence intervals that preserve source-episode clustering, so that repeated snapshots do not inflate apparent sample size.
27. As an analyst, I want each agent pair and handoff direction reported separately, so that dependencies and asymmetric effects remain visible.
28. As an analyst, I want switching-frequency curves and directional handoff matrices, so that the central findings are easy to inspect.
29. As an analyst, I want within-game normalization before any cross-game aggregation, so that reward scales do not dominate comparisons.
30. As a reader, I want example videos selected by stated criteria, so that qualitative examples can be interpreted alongside the complete results.
31. As a reproducer, I want source revisions, dependency versions, ROM identity, action mappings, and all random seeds, so that the evaluation conditions can be reconstructed.
32. As a reader, I want conclusions that distinguish policy incompatibility from memorization, so that the evidence is not overstated.

## Implementation Decisions

- **Accepted scope:** frozen-policy evaluation only; modern DQN is the consistent algorithm and training protocol for primary experiments. A different algorithm or protocol requires a separately identified secondary study.
- **Accepted primary estimand:** receiving-policy continuation return minus source-policy continuation return from the same saved evaluation state, at 1,000 agent decisions with a horizon of 1,000 agent decisions or episode end. Negative effects indicate worse performance following the handoff. Additional times and horizons are secondary.
- **Accepted outcome hierarchy:** directional paired continuations are primary; repeated-switching episode returns are secondary because they also reflect changes in subsequent state visitation.
- **Accepted selection separation:** calibration determines checkpoint selection and analysis thresholds before final evaluation. The matching margin and practical-loss threshold are separate quantities. Their numerical values remain unresolved.
- **Accepted scope fallback:** complete Breakout first. Extend to Seaquest and MsPacman only if checkpoint availability, baseline performance, matching, and resources support them. Report lack of a suitable pair rather than weakening criteria after final evaluation.
- **Accepted resource discipline:** benchmark speed before fixing final counts, and prioritize primary experiments within a fixed compute, elapsed-runtime, and storage budget. Actual resource limits remain unspecified.
- **Policy component:** reuse upstream AtariNet, compressed checkpoint loading, and the epsilon-greedy action-selection rule. Run networks in evaluation mode without gradient tracking. Preserve input scaling and action indexing.
- **Environment component:** reuse ALEModern with four stacked grayscale 84-by-84 observations, action repetition of four emulator frames, sticky-action probability 0.25, minimal actions, and a default limit of 108,000 emulator frames. Rewards used for evaluation are unclipped. Preserve upstream reset, preprocessing, and episode-termination semantics.
- **Configuration contract:** identify game, checkpoint manifest entries, environment seeds, exploration seeds, calibration versus final split, schedule, initial controller, epsilon, handoff time, continuation horizon, and output destination. Reject ambiguous units and distinguish agent decisions from emulator frames.
- **Checkpoint manifest:** identify algorithm, protocol, game, training seed, checkpoint step when known, source artifact, content hash, and selection evidence. Multiple checkpoints from one training run may be candidates but cannot become independent agents.
- **Selection plan:** begin with approximately 20–30 calibration episodes per candidate. Select high-performing checkpoints from distinct training seeds using a criterion fixed before selection. A matching margin of 10% of a fixed game-specific reference score is a proposal, not a settled numerical rule. The candidate set, reference score, and exact matching rule must be frozen before selection.
- **Final-count plan:** approximately 100 final solo episodes per selected agent is an initial target, subject to pilot variability and runtime. No final sample size is currently committed.
- **Shared-control runner:** maintain one environment and one observation stack. A handoff changes only the policy selecting the next action; it does not reset history, environment state, or the episode clock.
- **Schedules:** support solo A and B, A handing to an identical copy, single A-to-B and B-to-A handoffs, periodic alternation every 1, 10, 100, or 1,000 agent decisions, and random switching with matched expected frequency. Balance initial controllers. Precisely document the first switching boundary and random-schedule law before runs.
- **Exploration:** use epsilon 0.001 for primary evaluation and epsilon zero as a diagnostic. Seed and preserve action-selection randomness explicitly; network construction or diagnostic inference must not accidentally perturb the evaluation random stream.
- **Snapshot component:** capture emulator state including RNG, sticky-action history, wrapper observation history, episode counters, and every external random-generator state used by evaluation. Include schedule and controller state where needed for exact resumption. Verify preservation empirically rather than assuming an emulator clone captures Python-side state.
- **Continuation runner:** for each source episode reaching the handoff time, restore the same complete snapshot before each branch. Stop each branch at the common horizon or episode termination and retain the resulting unclipped continuation returns. Record ineligible episodes and their termination times. The precise coupling of branch randomness remains a design item to settle before final runs.
- **Result contract:** retain run and source-episode identifiers, configuration identity, checkpoint identities, seeds, controller identity, handoff boundaries, requested actions, rewards, lives, termination reasons, decision counts, and emulator frame counts where available. Keep episode summaries separate from optional detailed traces while preserving their association.
- **Reproducibility manifest:** record project and upstream revisions, checkpoint hashes, dependency versions, ROM identity, action mapping, seeds, and the effective environment settings. Distinguish game-over from frame-limit termination if observable; explicitly mark reasons the API cannot distinguish.
- **Diagnostics:** compute greedy action disagreement on the same observations, and visitation mismatch against receiving-agent solo observations using a fixed shared representation. Representation choice, fitting data, distance measure, sampling rules, and post-handoff event window are unresolved and must be fixed before final analysis.
- **Analysis:** report solo means and confidence intervals, switching returns, and directional handoff effects for each pair and game. Compare periodic-switching returns with each solo agent and their mean; the mean is descriptive rather than an exact causal counterfactual.
- **Resampling:** bootstrap paired continuation differences by source episode; retain all snapshots belonging to a sampled episode together. Pairs sharing agents are dependent. Three training seeds provide limited evidence about the population of trained policies.
- **Cross-game reporting:** normalize within games before aggregation. The normalization reference remains unresolved; raw game-specific results must remain available.
- **Video examples:** save successful and failed handoffs using explicit selection criteria fixed before choosing examples. Capture sufficient state or traces for replay, subject to verified determinism and the storage budget.
- **Artifacts:** deliver evaluation code, configurations, checkpoint manifest, episode-level data, reproducible analysis, switching-frequency curves, directional handoff matrices, example videos, and a methods-and-results report.

## Testing Decisions

- **Accepted main seam:** exercise the configured evaluation runner through its returned results and persisted traces. The user approved this seam during implementation. This is the highest useful behavioral boundary for solo, switching, and paired continuation experiments. The project initially had no test suite or test seams to reuse.
- Use a small deterministic environment and policy fixture at the runner boundary to check schedule timing, controller selection, reward accounting, and termination behavior without requiring checkpoint downloads or ROMs for every check.
- Run integration checks using the real ALEModern environment and a real frozen policy before scaling. Fixtures alone cannot establish correct cloning, preprocessing, or sticky-action behavior.
- Restore a complete snapshot and replay the same action sequence. Require matching observations, rewards, lives, termination signals, and decision/frame counters for the replay horizon, including stochastic sticky actions.
- Compare uninterrupted control with an identical-copy handoff under identical randomness. Require the same requested actions, observations, rewards, and episode termination. Include epsilon 0.001 so exploration-state errors are observable.
- Verify that a handoff preserves the existing observation history and episode clock. Do not accept a test that passes only because a fixture silently rebuilds the stack.
- Verify configured decision boundaries for single and periodic switches, including interval one, and reproducible random schedules. Verify the expected random switching frequency under the ultimately selected law.
- Verify unclipped reward accounting with rewards whose magnitudes exceed one and whose sum differs from a clipped sum.
- Verify that ineligible episodes produce eligibility records rather than continuation observations, and that continuations stop correctly at either termination or horizon.
- Test analysis behavior using known episode-level effects and repeated snapshots to establish correct source-episode clustering, pair/direction labeling, and separation of calibration and final data.
- Verify compatibility with the original Python 3.9, PyTorch 1.11, and ALE 0.7.4 environment before scale-up. Record actual versions and any deviations; cloning and inference parity must be revalidated for a substitute environment.
- Tests should assert externally observable trajectories, outputs, and invariants rather than private method calls or the arrangement of internal modules.

## Out of Scope

- New reinforcement-learning training, fine-tuning, or adaptation during evaluation.
- Counting checkpoints from a shared training run as independent agents.
- Mandatory inclusion of Seaquest or MsPacman when feasibility checks fail.
- Mandatory completion of every secondary setting before primary experiments.
- Inferring memorization or absence from the training distribution from handoff losses or visitation mismatch alone.
- Claiming statistical equivalence solely because solo point estimates satisfy the matching criterion.
- Broad population claims that ignore the limited number of independent training runs.
- Treating a descriptive solo-score average as the exact causal counterfactual for repeated switching.

## Further Notes

### Decision status

The user accepted the primary outcome and its fixed time/horizon, separate practical-loss and matching thresholds, a resource-bounded benchmark-first approach, and a Breakout-first completion criterion. Existing architecture decision records capture these agreements.

The following interview recommendations were **not answered** and must not be represented as accepted decisions: a local-first pilot, treating all eligible directional comparisons within a game as one confirmatory family with multiplicity adjustment, and fixing final sample sizes without significance-driven extensions. Actual compute access, elapsed-runtime limits, storage limits, numerical thresholds, and target precision remain unresolved. The user subsequently approved the runner testing seam and initial commit 2c5f6cf as the implementation review baseline. Resolve the remaining choices before dependent final evaluation work; they do not prevent reversible implementation or compatibility checks.

### Upstream findings

Read-only inspection identified [atari-agents](https://github.com/floringogianu/atari-agents) at revision `263f877a3a77b37481af657415e53fa694035726`. These findings establish implementation inputs, not measured baseline performance.

- The upstream [README](https://github.com/floringogianu/atari-agents/blob/263f877a3a77b37481af657415e53fa694035726/README.md) describes three modern DQN training seeds and 51 sampled checkpoints per run; the best checkpoint is not guaranteed to be included. Archive contents and a common checkpoint-selection convention still need verification.
- The public [Breakout archive metadata listing](https://storage.googleapis.com/storage/v1/b/bitdefender_ml_artifacts/o?prefix=reinforcement_learning%2Fatari_agents%2FDQN_modern%2FBreakout%2F) exposes seed archives 0, 1, and 2 under the migrated `reinforcement_learning/atari_agents` prefix. Each archive is approximately 320 MB. Avoid the stale README prefix; verify whether necessary members can be retrieved selectively before committing to full archives. No checkpoints have been downloaded.
- Upstream [inference](https://github.com/floringogianu/atari-agents/blob/263f877a3a77b37481af657415e53fa694035726/play.py) uses the default CPU Torch random stream for epsilon-greedy selection. Upstream [ALEModern](https://github.com/floringogianu/atari-agents/blob/263f877a3a77b37481af657415e53fa694035726/ale_env.py) maintains observation history outside the emulator; emulator cloning alone is insufficient.
- ALE 0.7.4 [Python bindings](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/v0.7.4/src/python/ale_python_interface.hpp) expose RNG-inclusive cloning; ordinary cloneState defaults to excluding RNG. Select an RNG-inclusive API and prove replay fidelity on the installed build.
- The original [environment export](https://github.com/floringogianu/atari-agents/blob/263f877a3a77b37481af657415e53fa694035726/environment.yml) is Linux/CUDA-oriented. The local machine is macOS ARM64, so exact environment compatibility is unproven and requires an explicit check.
- The final report must reproduce the repository-supplied `gogianu2022agents` bibliography entry rather than inventing citation metadata.

### Milestones and completion gates

1. **Week 1 — Feasibility and baselines:** verify environment compatibility, inspect and load necessary checkpoints, benchmark rollout speed, run calibration solo episodes, and document selection. Complete when baselines are reproducible and either suitable agents are selected or the selection failure is documented. Freeze feasible experiment counts only after the resource budget is known.
2. **Week 2 — Handoff infrastructure:** implement schedules, complete snapshots, and identical-policy controls. Complete when replay fidelity, handoff history preservation, schedule boundaries, and unclipped returns pass behavioral validation.
3. **Week 3 — Primary evaluation:** run paired continuations and the feasible secondary switching-frequency experiments after selection and analysis settings are fixed. Complete when primary results include confidence intervals and eligibility accounting.
4. **Week 4 — Analysis and report:** analyze failure cases, generate reproducible figures and selected videos, and verify the reproduction procedure. Complete when the report answers whether handoffs reduce performance, whether direction matters, and how frequency affects performance, within the tested scope and uncertainty.

