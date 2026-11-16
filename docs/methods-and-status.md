# Frozen-policy evaluation: methods and current status

The implementation targets the study in GitHub issue #1. No pretrained-agent rollout, calibration score, final effect estimate, or example video has been produced. The local Breakout ROM is absent. The native OpenCV 4.5.3 Mac wheel cannot import because its Homebrew FFmpeg library is absent. An isolated Linux/amd64 image now imports all pinned dependency versions successfully, and all 26 tests pass there, including original-network inference parity with synthetic weights. The Linux image uses Python 3.9.25 and Torch 1.11.0+cpu rather than the original Python 3.9.0/CUDA build; ALE is the public 0.7.4 wheel rather than the original custom build. These differences are recorded and real-game compatibility remains unverified until a licensed ROM is available.

## Implemented protocol

Use modern DQN policies from three distinct training seeds. Reuse the pinned atari-agents network, checkpoint loader, epsilon-greedy rule, and ALEModern wrapper without modifying the upstream sources. Evaluate on CPU with deterministic Torch operations, one inference thread, evaluation mode, and no gradient tracking. Primary epsilon is 0.001; zero is a diagnostic. Validation additionally forces exploration with epsilon one to exercise RNG restoration.

Each environment has a shared four-frame stack. Handoffs occur before the action at the configured zero-based decision boundary; interval K first changes control at decision K after exactly K source decisions. Every decision advances at most four emulator frames. Sticky probability is 0.25; the default episode cap is 108,000 emulator frames. Rewards remain unclipped, and a mismatch against the wrapper's true reward fails the run.

Random alternation uses a Bernoulli switching hazard of 1/K at every decision after decision zero. Dwell times are geometric with mean K. Balanced secondary conditions run both starting orientations for every environment seed, using the same schedule seed; these orientations are clustered together in analysis. This doubles the number of episodes for each balanced condition.

Primary paired continuations use tau=1,000 and H=1,000 decisions. An episode ending on or before the handoff boundary is ineligible. Restore RNG-inclusive ALE system state, sticky-action history, the wrapper stack, adapter counters, observation, and loaded Python/NumPy/Torch RNG states before each branch. Both branches start with common RNG states; this does not require their subsequent realized randomness to remain identical after trajectories diverge. The schedule RNG is separate from action-selection RNG. Paired branches use fixed controllers, so there is no active switching schedule to restore in these snapshots.

The source policy continues in one branch; the receiving policy controls the other. Delta equals receiving return minus source return over H or termination. Eligibility is reported per source/direction. This estimand is conditional on surviving to tau. Full-episode periodic/random switching evaluates a secondary effect that also includes changes in subsequent state visitation.

## Selection and inference

Use calibration data exclusively for checkpoint selection. Set a fixed positive game reference, matching fraction, minimum standalone score, and minimum calibration count. The deterministic selection rule first seeks three mutually matched distinct training seeds, then two; within each size it maximizes the weakest solo mean, then the sum, then breaks ties by checkpoint identity. Identical-policy aliases never count as independent agents. A failure to match remains a reported outcome.

The matching rule, its reference and floor, and the separate practical switching-loss threshold are unresolved numerical study choices. The template uses a proposed matching fraction of 0.1 and 25 calibration episodes; these values require review before use. Final episode counts remain provisional. A frozen plan records all final configuration hashes, checkpoint manifest and validation hashes, thresholds, desired precision, and per-run runtime/storage limits. Final seeds must be disjoint from calibration seeds.

Bootstrap source episodes, retaining all observations from a selected episode. For balanced full episodes, keep both initial orientations together. Report each pair/direction separately, with pointwise descriptive percentile intervals. One independent episode is insufficient for an interval and is reported with null bounds. Multiplicity-adjusted confirmatory inference has not been agreed or implemented; the tool does not label any direction statistically significant. Three training seeds do not support broad population claims. Normalize by explicit positive within-game references before any cross-game comparison.

Frequency figures include both solo baselines and their descriptive mean. The mean is not a causal counterfactual. Analysis keeps games, data splits, exploration settings, configurations, and checkpoint sets separate. Calibration/final results must not be pooled for final estimates.

## Diagnostics and videos

Action disagreement uses greedy actions on common sampled observations. Visitation mismatch uses a fixed 49-dimensional representation: 12-by-12 mean pooling of the last 84-by-84 grayscale frame, normalized to [0,1], giving a 7-by-7 grid. The distance is nearest-neighbor Euclidean distance to sampled receiving-policy calibration solo observations. This simple visual metric is a provisional explanatory diagnostic, is sensitive to the reference sample size, and does not establish absence from training. The code records its identity in analysis artifacts and the frozen plan.

The default immediate-event window is 10 agent decisions. Handoff events report return, life loss, and termination within that window; overlapping windows at frequent switches share outcomes and are descriptive. Horizon-censored windows are marked. The receiving and source branches retain their own post-boundary event traces.

For every direction, video selection chooses the largest negative delta and largest positive delta when present, breaking ties by episode identity. These are explicitly descriptive extremes, not representative frequency estimates. Replay the saved requested actions from the original seed, check every observation hash/reward/termination signal, and encode at 15 decision frames per second. A replay mismatch fails the export.

## Validation and remaining work

Standard-library runner tests cover stochastic snapshot replay, external exploration RNG restoration, identical-copy trajectories, stack/timing preservation, schedule boundaries and frequency, eligibility, early termination, unclipped rewards, and persisted result analysis. A separate integration test uses the original Torch network and compressed checkpoint format with synthetic weights to check inference/loading parity, not pretrained skill or emulator compatibility. It skips in the native Mac environment because OpenCV cannot import and passes in the prepared Linux environment. All 26 Linux tests pass with no skips; typechecking also passes.

The final step-50000000 checkpoint from each of training seeds 0, 1, and 2 has been retrieved before observing any scores. Combined checkpoint payload is 18,808,005 bytes; archives were accessed with bounded HTTP ranges. Hashes and original archive/member provenance are recorded in the candidate manifest. Before final experiments, provide a licensed Breakout ROM, validate real-ALE replay, benchmark real rollouts, collect calibration episodes, select agents, and freeze thresholds, counts, precision targets, and resource limits. Real-ALE validation reports are mandatory inputs to final runs. Seaquest and MsPacman remain conditional extensions.

The report's substantive answers remain unmeasured: do handoffs reduce performance, is the effect directional, and how does switching frequency change performance? The implementation must not substitute fixture outcomes for those answers.

## Citation

Pretrained agents and upstream evaluation components: Gogianu et al., Atari Agents (2022), `gogianu2022agents`. The repository-supplied bibliography entry is preserved verbatim in citation.bib.
