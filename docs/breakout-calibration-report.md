# Breakout calibration and infrastructure validation

The Linux evaluation environment is operational, the authorized ROM is installed locally, and standalone calibration is complete. These solo results do not establish whether handoffs reduce performance. The subsequent directional study is a separate final evaluation under a frozen protocol, without an equal-skill claim.

## Agents and protocol

Use the final checkpoint at step 50,000,000 from each of three distinct modern DQN training seeds. Checkpoint content hashes and archive/member provenance are in [the manifest](../configs/checkpoints.json). The three copy aliases are implementation controls, not additional independent agents. No RL training was performed.

All measurements use the original upstream network, compressed checkpoint loader, epsilon-greedy rule, and ALEModern processing. Evaluation uses epsilon 0.001, unclipped rewards, sticky probability 0.25, four stacked grayscale frames, action repetition of four emulator frames, and the 108,000-emulator-frame episode limit. Reset behavior, including policy-selected FIRE actions, follows upstream.

The container uses Python 3.9.25, Torch 1.11.0+cpu, ALE 0.7.4, NumPy 1.22.3, and OpenCV 4.5.3.56. This preserves the specified version families; it is not the original Python patch level, CUDA build, or custom ALE build. See [the compatibility report](compatibility-linux.json).

## Validation

- The initial 18 real-ALE validation cases passed across the three checkpoints and their copy aliases at epsilon 0.001, zero, and one. Broader controls later exposed a native ALE sticky-action restoration defect missed by those cases; the original [validation evidence](breakout-validation.json) is retained as historical evidence and superseded. Seeded action replay fixes restoration and passes the [new validation](breakout-validation-replay.json), a mid-game regression, and 29 eligible copy controls with identical full trajectories. See [ADR 0004](adr/0004-reconstruct-sticky-state-from-seeded-action-history.md). Solo calibration uses no restoration and is unaffected.
- Replay at the primary tau=1,000 and H=1,000 decision settings also passed exactly. The first pilot episode supplied the fixed prefix and continuation actions; restored observations, rewards, lives, termination, and counters matched the untouched continuation. [Primary-setting evidence](breakout-primary-replay.json).
- Full replay of the first pilot episode also exported successfully to `results/breakout-pilot/verified-solo-replay.mp4`, checking every observation, reward, and termination signal. The video preserves the native 160-by-210 size at 15 decision frames/second. This is a solo replay check, not a selected handoff outcome. [Export metadata](breakout-video-check.json).
- The Linux unit/integration suite passes, including original-network inference parity. The analysis additionally streams file hashing and discards unused per-step records before retaining analysis data, keeping the full calibration analysis within the 3 GiB container limit.

## Runtime

The three-episode pilot processed 23,425 agent decisions in 35.88 seconds: **652.88 decisions/second**. The complete 75-episode calibration took **577.63 seconds**, or **9.63 minutes**, at **625.27 decisions/second**. Calibration traces occupy approximately **390.6 MiB**, below the one-hour/3 GiB execution limits.

These are wall-clock measurements for the local Linux/amd64 container under Rosetta, with one Torch inference thread. They are not emulator real-time durations or guarantees for other hardware.

## Standalone calibration results

Each checkpoint received 25 episodes on environment seeds 1000–1024, with explicit separate exploration and schedule seeds. Pilot and validation seeds were separate. Intervals below are pointwise 95% percentile bootstrap intervals, using 10,000 source-episode resamples and bootstrap seed 2026.

| Agent | Episodes | Mean unclipped return | 95% interval | Mean agent decisions | Eligible at tau=1,000 |
|---|---:|---:|---:|---:|---:|
| seed0 | 25 | 174.88 | 136.80–215.00 | 10,754.84 | 25/25 |
| seed1 | 25 | 155.08 | 115.72–196.20 | 1,829.80 | 24/25 |
| seed2 | 25 | 180.32 | 142.24–218.80 | 1,862.40 | 24/25 |

The estimated returns are close relative to their uncertainty, but the data do not establish equivalence. Episode lengths differ substantially: seed0 takes roughly six times as many decisions as the other agents, and four of its episodes reached the frame cap. That difference must remain visible when interpreting fixed-horizon continuations and timing effects. It is not itself evidence of handoff loss or memorization.

The pairwise absolute calibration-mean differences are 19.80 (seed0/seed1), 5.44 (seed0/seed2), and 25.24 (seed1/seed2). The matching reference, margin, minimum score, and separate practical-loss threshold remain choices to freeze before final evaluation. No agent pair has yet been formally selected. Under the proposed, unaccepted rule of a 10% margin relative to the pooled calibration mean of 170.0933, only seed0/seed2 would qualify; that statement is conditional on adopting that rule.

## Data and reproduction

- [Portable episode records](../data/breakout-calibration/episodes.jsonl), [CSV](../data/breakout-calibration/episodes.csv), and [summary with eligibility and duration statistics](../data/breakout-calibration/summary.json).
- [Provenance manifest](../data/breakout-calibration/run.json) and [analysis settings/benchmark measurements](../data/breakout-calibration/analysis.json).
- The complete action traces and observation diagnostics remain locally in `results/breakout-calibration/records.jsonl`; the portable dataset deliberately contains episode summaries only. Its manifest links the original trace hash.

Reproduce the reported return intervals from the portable data:

```sh
bash scripts/linux.sh analyze --records data/breakout-calibration/episodes.jsonl --output results/calibration-reproduction --bootstrap-seed 2026 --repetitions 10000
```

This reproduction was checked against analysis of the full trace: means, interval bounds, and episode counts match exactly. Observation-level diagnostics and video replay require the full local traces.

Before final runs, freeze the matching rule, practical-loss threshold, sample sizes, desired precision, and runtime/storage budget. Keep final seeds disjoint from all calibration data. Then evaluate selected pairs with the predefined tau/H, solo references, self-switch controls, and frequency schedules. Report pairs separately and preserve source-episode dependence.

Pretrained agents and upstream evaluation components are cited using the repository-supplied `gogianu2022agents` [bibliography entry](citation.bib).
