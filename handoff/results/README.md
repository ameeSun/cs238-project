# Experiment results

Start with the [observations](../observations.md) for the study design, findings, and limitations. The [experiment README](../README.md) gives the exact commands for regenerating these files.

| What to inspect | Files |
| --- | --- |
| Standalone returns across the ten reset seeds | [Seed-level returns](tables/standalone_seed_returns.csv), [summary statistics](tables/standalone_summary.csv) |
| Handoff returns and paired differences | [Summary with bootstrap intervals](tables/branch_summary.csv), [step 25 heatmap](figures/paired_difference_t25.png), [step 150 heatmap](figures/paired_difference_t150.png), [seed-level plot](figures/seed_paired_continuations.png) |
| Full recorded trajectories and saved states | [Episodes](episodes.csv), [branches](branches.csv), [transition log](transitions.parquet), [snapshot index](snapshots.csv), [snapshots](snapshots/) |
| Restoration diagnostics | [Fidelity table](fidelity/fidelity_table.csv), [per-step comparison](fidelity/per_step.parquet), [reference and restored trajectories](fidelity/) |
| Software and checkpoint provenance | [Checkpoint inventory](checkpoint_inventory.json), [executed config](executed_config.yaml), [run provenance](provenance.json), [experiment package versions](pip_freeze.txt) |

The [figures directory](figures/) also contains continuation-return heatmaps and angle, angular-velocity, action, and reward traces from reset seeds 0 and 1. The two handoff times leave 175 and 50 transitions, respectively, so their raw return totals cover different horizons.
