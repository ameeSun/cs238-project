# Observations

## What was run

On macOS ARM64 with CPU inference, two SAC checkpoints were evaluated on reset seeds 0–9. The run produced 20 uninterrupted 200-step episodes, 40 snapshots immediately after steps 25 and 150, and 80 recipient continuations, for 13,000 logged transitions. All original episodes and branches ended by time-limit truncation; none terminated early. Returns are undiscounted raw environment rewards. The exact configuration and software environment are recorded in `results/`.

## Checkpoint provenance & limitations

The selected checkpoints are [sac_a](https://huggingface.co/qgallouedec/sac-Pendulum-v1-3420645740/tree/c1e97b990bf6145abc5ba9397e2915d30813ff55) and [sac_b](https://huggingface.co/qgallouedec/sac-Pendulum-v1-1194698695/tree/823bde609e7386ed8d2726fefb62dde7b9b04706). Their cards describe 20,000 training steps and no normalization. Their Zoo argument files specify seeds 3420645740 and 1194698695 respectively, yet **both saved SB3 model data objects report seed 0**. All 32 stored policy tensors differ between the two checkpoints, but this seed discrepancy means independent training cannot be verified from the available artifacts. No assumption about why the fields disagree is made. The original training wrapper stack and evaluation seeds are unknown. The source training environment used older Gym and SB3 versions; this evaluation loads the checkpoints using Gymnasium, Shimmy and SB3 2.3.2, which emits an old-Gym compatibility warning.

The Python environment inherited system site packages. Startup reported a `zope_schema` namespace `.pth` error but continued; pip reported success, and the adapter tests, fidelity check, experiment and analysis completed. The analysis additionally printed Arrow messages that sandbox restrictions prevented CPU-cache and NEON `sysctl` queries. The exact package list and experiment warnings are in the provenance files. A clean-environment reproduction has not been run.

## State-restoration diagnostics

The pre-experiment fidelity check compared 12 restored-self continuations (3 seeds × 2 donors × 2 handoff times) in a fresh process against their uninterrupted counterparts. Across 1,350 transitions, observation, physical state, policy input and action, environment action, reward, termination flag, truncation flag, and elapsed-step values were exactly equal; all maximum absolute differences were zero. Timing measurements were recorded separately. The main dataset's 40 restored-self branch returns also have zero difference from their original donor continuations. See `results/fidelity/fidelity_table.csv` and `per_step.parquet`.

## Descriptive observations

Standalone returns across the ten seeds averaged -131.17 (sample SD 83.91) for sac_a and -132.74 (SD 85.30) for sac_b. The mean seed-paired standalone difference, sac_b minus sac_a, was -1.57; its 95% seed-block percentile bootstrap interval was [-3.17, -0.44]. Individual returns are in `results/tables/standalone_seed_returns.csv`.

| Handoff after step | Donor → recipient | Mean continuation return | Mean paired difference | 95% bootstrap interval for paired difference |
| --- | --- | ---: | ---: | ---: |
| 25 | sac_a → sac_b | -17.05 | -0.151 | [-0.219, -0.088] |
| 25 | sac_b → sac_a | -22.40 | 0.109 | [0.031, 0.166] |
| 150 | sac_a → sac_b | -0.662 | -0.054 | [-0.056, -0.052] |
| 150 | sac_b → sac_a | -0.614 | 0.055 | [0.055, 0.055] |

Paired differences compare each recipient with the original donor continuation from the same snapshot. The individual seed differences at step 25 range from -0.396 to 0.018 for sac_a → sac_b and from -0.183 to 0.209 for sac_b → sac_a. At step 150 they range from -0.058 to -0.051 and from 0.055133401 to 0.055133427 respectively. The final interval rounds to the same value at three decimal places; full precision appears in the summary table. The original and restored-self diagonal values and all seed-level observations are in the tables and figures. The 25-step handoff leaves 175 transitions, while the 150-step handoff leaves 50; raw continuation returns across these handoff times therefore have different horizons and should not be compared directly.

Intervals use 2,000 percentile bootstrap resamples with bootstrap seed 238228, sampling whole reset-seed blocks. Ten seeds are limited, and the near-identical late-stage values in one cell should not be taken as broad evidence beyond these checkpoints and starting states.

## Open issues & questions raised by the data

- The checkpoint seed discrepancy leaves their independent training provenance unresolved. Can the original training records or authors establish how the saved model seed relates to the Zoo argument seed?
- How representative are these ten reset seeds and the late-episode states of other initial conditions? The logs and intervals describe only the present seed design.
- Would the same fidelity results and numerical observations reproduce in a clean environment or on another CPU platform? Exact floating-point agreement across platforms has not been established.
