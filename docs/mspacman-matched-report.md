# MsPacman: shared control after capability assessment

This follow-up tests the fixed modern-DQN seed-0/seed-1 pair. The pair was chosen after the earlier switching pilot; both new stages were locally frozen before fresh outcomes. No training or checkpoint reselection was performed. Earlier scores are excluded from these estimates.

**Main finding:** the pair met the predefined ±400-point capability-equivalence criterion, narrowly, and both switching schedules subsequently scored below both constituent solos on independent fresh episodes under the five-comparison adjusted analysis. Comparable standalone mean returns did not ensure good shared-control performance for this pair.

## Capability assessment

The fresh assessment contains 600 full games on 300 common seeds. Capability is expected unclipped full-game return under the declared protocol. The fixed tolerance is ±400 points, 10% of a 4000-point reference; it does not imply identical local skills or behavior.

| Policy | Episodes | Mean return [pointwise 95% interval] | Mean decisions |
|---|---:|---:|---:|
| solo-seed0 | 300 | 3980.10 [3838.87, 4118.70] | 1470.9 |
| solo-seed1 | 300 | 4184.73 [4055.37, 4314.17] | 1559.4 |

Seed0 minus seed1: **-204.63 [-398.10, -13.50] points**, using a paired 95% percentile-bootstrap interval.

Assessment verdict: **equivalent_within_margin**. The gate requires the entire nondegenerate interval strictly inside (-400, +400). This 95% criterion is conservative relative to a conventional 90% TOST interval criterion; bootstrap coverage remains approximate.

![Capability gap and fixed equivalence margins](../data/mspacman-capability-assessment/equivalence.png)

The interval clears the nearest equivalence boundary by **1.90 points**. The verdict applies to the chosen tolerance.

The assessment does not establish equivalence within a tighter ±200-point margin. This sensitivity statement does not change the predefined gate.

The interval also excludes zero: statistical evidence of a nonzero mean difference can coexist with equivalence within a wider practical tolerance.

## Independent switching confirmation

Confirmation contains 400 games on 100 fresh blocks: both solos and periodic switching at K=1 and K=100. The schedules start with the same policy within each seed block and balance starting agents 50/50. All assigned episodes are retained.

| Condition | Mean return [pointwise 95% interval] | Mean decisions | Reward / 1000 decisions | Episodes with handoffs |
|---|---:|---:|---:|---:|
| periodic-seed0-seed1-K1 | 1892.10 [1813.40, 1971.60] | 1032.3 | 1832.8 | 100/100 |
| periodic-seed0-seed1-K100 | 1931.90 [1825.20, 2045.00] | 970.2 | 1991.2 | 100/100 |
| solo-seed0 | 4202.50 [3955.70, 4444.30] | 1541.1 | 2727.0 | 0/100 |
| solo-seed1 | 4281.60 [4061.40, 4501.10] | 1559.8 | 2744.9 | 0/100 |

The five comparisons below form one prespecified family. Intervals use 100000 common seed-block bootstrap draws and Bonferroni alpha=.05/5 (99% marginal intervals; approximate 95% family coverage). Positive differences favor the first named condition.

| Contrast | Mean difference [family-adjusted interval] | Supported direction |
|---|---:|---|
| K1-minus-seed0 | -2310.40 [-2640.80, -1960.80] | Decrease |
| K1-minus-seed1 | -2389.50 [-2677.50, -2101.60] | Decrease |
| K100-minus-seed0 | -2270.60 [-2589.80, -1945.50] | Decrease |
| K100-minus-seed1 | -2349.70 [-2655.20, -2039.00] | Decrease |
| K1-minus-K100 | -39.80 [-216.30, +132.80] | Unresolved |

![Primary switching and frequency effects](../data/mspacman-capability-confirmation/primary-effects.png)

![Switching returns and solo references](../data/mspacman-capability-confirmation/switching-frequency.png)

**K=1: lower than both solos.**

**K=100: lower than both solos.**

Relative to the lower-scoring solo mean in confirmation, the observed reductions were 55.0% at K1 and 54.0% at K100. These are descriptive ratios; the primary inferential results are the paired raw-score contrasts above.

K1 is **not resolved as different** relative to K100 under the same adjusted family. An unresolved interval is not evidence of equivalence.

The confirmation solo gap is -79.10 [-382.40, +219.60] points (descriptive 95% interval). This fresh estimate is reported transparently and does not retroactively alter assessment eligibility or sample counts.

## Verification and interpretation

Assessment: independent audit passed 600 episodes / 909,110 decisions, including 24,856 shared-input samples. All 12 copy comparisons and 3 snapshot replays passed. Runtime including setup/controls: 16.35 minutes with two isolated workers.

Confirmation: independent audit passed 400 episodes / 510,346 decisions, including 13,982 shared-input samples. All 12 copy comparisons and 3 snapshot replays passed. Runtime including setup/controls: 9.13 minutes with two isolated workers.

The passing criterion concerns mean full-game performance within ±400 points under epsilon=.001, sticky-action probability .25, action repetition of four and a limit of108000 emulator frames. Handoffs retain the same environment, observation stack and clock. Rewards are unclipped. No automatic serving or life-loss reset is added.

A confirmed switching loss after a passing capability gate supports the conclusion that comparable standalone returns do not guarantee good shared-control performance for this pair. It does not establish memorization, missing training states, equal statewise ability, a particular behavioral mechanism, or a population-level property of RL agents. The practical tolerance is a design choice. Individual episodes and agent pairs across this project are not independent training-run replications.

[Frozen protocol](mspacman-matched-protocol.md) · [Joint plan](../configs/mspacman-matched-plan.json) · [Configuration](../configs/mspacman-matched.json)

## Reproduction

Numerical reproduction requires NumPy but no ROMs or checkpoints. Use new output directories:

```sh
python -m switching.mspacman_matched analyze \
  --source data/mspacman-capability-assessment \
  --output results/mspacman-assessment-reproduced
```

```sh
python -m switching.mspacman_matched analyze \
  --source data/mspacman-capability-confirmation \
  --output results/mspacman-confirmation-reproduced
```

For real-ALE collection use the original-dependency Docker environment in [the MsPacman reproduction guide](mspacman-reproduction.md), replacing the module with switching.mspacman_matched, the plan with configs/mspacman-matched-plan.json, and adding --stage assessment or --stage confirmation. Confirmation automatically checks the completed audited assessment gate. Each stage requires a new raw output directory. It refreshes its own compact data directory, so use a separate working copy when repeating published collections.

The independent raw-trace check remains scripts/audit-mspacman-pilot.py with the corresponding raw --source and compact --output. Raw traces, weights and licensed ROMs are excluded from Git. Numerical reproduction does not repeat emulator auditing. Pretrained agents: supplied [`gogianu2022agents` entry](citation.bib).
