# Reproducing the MsPacman pilot

The [protocol](mspacman-pilot-protocol.md) fixes 75 calibration episodes and 180 fresh evaluation episodes. The final evaluation uses all three passing training seeds, all three pairs, and K=1 and K=100. Calibration scores never enter the frequency-effect estimates. No policies are trained.

## Numerical results without Atari dependencies

From the repository root, use Python with NumPy installed:

```sh
python -m switching.mspacman_pilot analyze \
  --source data/mspacman-calibration \
  --output results/mspacman-calibration-reproduced
python -m switching.mspacman_pilot analyze \
  --source data/mspacman-switching-pilot \
  --output results/mspacman-pilot-reproduced
```

Each command verifies the compact input hashes and recomputes the complete seed-block bootstrap analysis. It does not rerun the emulator or independently validate actions. Compare the generated statistics.json with its published counterpart. Plot/report generation additionally requires Matplotlib:

```sh
python scripts/report-mspacman-pilot.py --bundle data/mspacman-calibration
python scripts/report-mspacman-pilot.py --bundle data/mspacman-switching-pilot
```

## Repeating real-ALE collection

Use a separate working copy to preserve published artifacts: collection writes a new raw output directory and refreshes the stage's compact data directory. Keep the frozen source/configuration files unchanged. The switching plan also pins the original completed calibration metadata and statistics. Repeating calibration changes runtime metadata; retain the published calibration bundle when verifying the published switching plan, or create a separately named new freeze for a new study.

Build the original-dependency Linux image described in the README. The prepared local setup uses Docker context colima-atari-study and image cs238-atari:modern. It runs Python 3.9.25, PyTorch 1.11.0 CPU, ALE 0.7.4, NumPy 1.22.3, Gym 0.23.1 and OpenCV 4.5.3.56. Use the pinned upstream revision in the environment probe; this is compatible with the original version families, not its original CUDA hardware/build.

Supply a licensed ROM at roms/ms_pacman.bin matching the [environment probe](mspacman-environment-probe.json), and retrieve only the three declared final checkpoint members. The [manifest](../configs/mspacman-checkpoints.json) contains their exact URLs, member paths and hashes; [acquisition provenance](../data/mspacman-checkpoint-acquisition/acquisition.json) records bounded range transfers. For example:

```sh
python -m switching checkpoint \
  https://storage.googleapis.com/bitdefender_ml_artifacts/reinforcement_learning/atari_agents/DQN_modern/MsPacman/0.tar \
  --member DQN_modern/MsPacman/0/model_50000000.gz \
  --output checkpoints/MsPacman/0/model_50000000.gz
```

Repeat for training seeds 1 and 2. Do not substitute other checkpoints or count multiple snapshots of one training run as independent agents. ROMs, checkpoint binaries and large raw traces are excluded from Git.

From the repository root, with a new raw output path:

```sh
docker --context colima-atari-study run --rm --platform linux/amd64 \
  --network none --cpus 2 --memory 3g --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$PWD,dst=/workspace" cs238-atari:modern \
  python -m switching.mspacman_pilot execute \
  --plan configs/mspacman-switching-pilot-plan.json \
  --output results/mspacman-switching-repeated
```

The image sets the working directory and ROM lookup path. Both stages first run 12 identical-copy comparisons and three snapshot replays. Failures or resource caps invalidate completion; do not analyze a partial cohort as complete. For the original calibration, substitute configs/mspacman-calibration-plan.json and a new output directory.

## Independent raw-trace audit

Raw traces remain local and are required for this check:

```sh
python scripts/audit-mspacman-pilot.py \
  --source results/mspacman-switching-pilot \
  --output data/mspacman-switching-pilot
```

The audit independently reconciles controllers, decision boundaries, requested actions, observations, rewards, lives, clocks, termination, copy digests and post-handoff windows against compact episode outcomes. It also exports episode-level action diagnostics. The numerical bundle reproduces effect estimates; it cannot replace this raw-trace check.

The primary comparison is K1 minus K100 with intervals adjusted across all three pairs. Solo contrasts and action diagnostics are secondary descriptive results. Passing calibration does not establish equivalent skill; requested direction disagreement does not by itself establish actual movement, route conflict or a cause of death. Cite the supplied gogianu2022agents entry in [citation.bib](citation.bib).
