# Seaquest setup, validation, and solo calibration

This is the first Seaquest stage, extending the completed Breakout work to a second game. It calibrates existing frozen policies and verifies infrastructure before any different-policy switching outcomes. It does not automatically launch a large switching experiment or claim score equivalence.

## Checkpoints and environment

Use the final `model_50000000.gz` checkpoint from each of the three distinct published modern-DQN Seaquest runs, chosen before calibration outcomes. Download only those checkpoints through bounded tar range requests. Retain their hashes and acquisition provenance in a separate Seaquest manifest; preserve all Breakout weights, configurations and results.

Reuse the pinned repository's AtariNet, compressed checkpoint loader, epsilon-greedy rule and ALEModern wrapper. The ROM is already present locally. Validate its hash and action mapping, use the original-dependency Linux runtime, four stacked 84×84 grayscale frames, action repetition four, sticky probability .25, epsilon .001, unclipped rewards, evaluation mode and inference without gradients, and a 108,000-emulator-frame limit. Use the ROM's minimal action count (18 here), never Breakout's hard-coded four-action count. No forced serving, launch reset, history flush, or life-loss reset is added.

The [ROM setup probe](seaquest-environment-probe.json) and [oxygen probe](seaquest-oxygen-validation.json) precede agent calibration. In 526 fixed-action probe observations, the count of white oxygen pixels at screen row 172, columns 49–111 matched min(RAM102,63) in all 526 cases. This validates a rendered bar width, not oxygen-related death attribution. Coordinates follow [OCAtari's source extractor](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py); the [ALE description](https://ale.farama.org/main/environments/seaquest/) supplies game context.

Record raw oxygen, sub position (RAM70, RAM97+33), crash-animation byte RAM105 and collected-diver byte RAM62. For exploratory state coverage only, label a state low oxygen when raw oxygen is 1–16, sub top is underwater (46<y<=141), and RAM105 is zero. Label other active underwater values 17–64 as normal. Zero, surfacing and crash states remain separately unclassified; zero oxygen at reset must not be mistaken for an oxygen emergency. Sample oxygen pixels every 25 decisions and report the agreement rate during natural policy play. Do not infer a cause of death from oxygen alone. Future low-oxygen handoff hypotheses need their own prospective design and validation.

## Validation before calibration

Use one separate episode per policy (environment seeds 149000–149002). Construct and load its 18-action model; verify finite Q outputs and evaluation/inference configuration. Run an uninterrupted policy and its independent identical copy with periodic handoffs at K=1,10,100,1000, each up to 1,100 decisions or game over. Reset to the same episode and exploration seed before every comparison, preserving the ongoing observation stack at handoffs. Exact action/reward/observation/frame/life/termination trace equality is required. Require real handoff exposure for K=1,10,100. For K=1000 report explicitly if the source episode ends before any handoff; this does not count as a successful K=1000 validation and must be resolved before a future K=1000 experiment.

Use the uninterrupted requested-action trace for a separate snapshot test: execute the first 100 actions, capture complete evaluation state, then compare an untouched continuation with the same actions after restoring via the previously validated seeded-action replay method. Require exact observations, rewards, lives and counters. An inability to reach this prefix or any mismatch blocks calibration.

Record initial policy behavior (first requested FIRE-containing action, first observed sub movement and first positive reward) without injecting actions. This diagnoses startup behavior rather than assuming that Breakout's launch failure or remedy applies. Validation episodes are not included in calibration estimates.

## Fixed calibration cohort and analysis

Evaluate exactly 25 full episodes per policy, reusing environment seeds 150000–150024 across policies. Exploration seed = environment seed +1,000,000; schedule seed = environment seed +2,000,000 (no switching in this stage). No outcome-dependent extension or replacement. Up to two spawned processes use independent emulators, models and RNGs, in five-episode shards, before deterministic source/episode-order merging.

Report mean and median unclipped returns, 95% percentile bootstrap intervals from 20,000 common environment-seed-block resamples, individual episode scores, episode lengths, termination reasons, survival to decision 1000, startup diagnostics, oxygen-state coverage and pixel validation. Benchmark both wall-clock throughput and summed per-episode throughput before planning the final count. Calibration episodes are unavailable for future final evaluation.

An operational candidate screen requires median return >=1000, at least 20/25 positive-return episodes and at least 20/25 episodes reaching decision 1000, alongside passed infrastructure controls. The modest return threshold screens for task engagement, not expert performance; the survival threshold supports the original tau=1000 paired design. Report failures rather than selecting more favorable checkpoints after outcomes. This screen is not a skill-matching rule. A future switching plan must compare against both solo agents, account for observed baseline differences, define any matching margin separately, and reserve fresh episode seeds.

Freeze this protocol, configuration, manifest, implementation, tests, probe summaries and reused code before validation/calibration. Record all provenance and raw decision traces. Produce a compact episode-results bundle, plots, and reproducible analysis. No different-policy switching effect or memorization conclusion follows from this pilot alone.
