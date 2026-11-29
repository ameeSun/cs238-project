# Pendulum policy handoffs

This exploratory dataset compares two pretrained SAC policies, here called `sac_a` and `sac_b`, on Gymnasium `Pendulum-v1`. The source repositories' training arguments list different seeds, but both model archives store seed 0. The policy tensors differ, but **independent training is not established** by the available metadata. Treat the data as a comparison of two distinct checkpoint policies, with that limitation. See [observations.md](observations.md) for findings and [checkpoint_inventory.json](results/checkpoint_inventory.json) for revisions, hashes and metadata.

## Reproduce

The recorded run used macOS ARM64, Python 3.12.0, CPU, Gymnasium 0.29.1, Stable-Baselines3 2.3.2, and PyTorch 2.12.0. The pinned dependency set was checked on that platform; other Python versions and platforms have not been verified. The original virtual environment inherited system packages, as documented in the provenance. The experiment package versions recorded at evaluation time are in [pip_freeze.txt](results/pip_freeze.txt). The published copy omits unrelated inherited packages and local paths. The requirements file pins the direct and transitive dependencies observed on this platform. `gym` and Shimmy support the old Gym spaces stored in the checkpoints. A clean virtual environment can be set up with:

```sh
cd handoff
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python src/inventory.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/fidelity.py
.venv/bin/python src/run_experiment.py
.venv/bin/python src/analyze.py
```

Checkpoint download requires network access. `inventory.py` downloads fixed revisions, hashes all downloaded artifacts and checks the hashes against the committed inventory when available; it stops on a network or hash error. Checkpoints are excluded from Git and are downloaded into `checkpoints/`. Running scripts overwrites the corresponding recorded outputs, including timings and provenance. The [run provenance](results/provenance.json) records the source file hash and the commit in the original workspace that contains the same file. CPU results and exact equality may depend on library and platform versions.

## Procedure and files

Each donor runs once per reset seed, and its state is saved immediately after steps 25 and 150. The two recipients then continue each saved state independently. Raw episode and branch returns use environment rewards. Each `paired_difference` is the recipient's continuation return minus the original donor continuation return from the same state; prefixes are excluded. Step-25 and step-150 raw continuation returns have different remaining horizons (175 and 50 steps), so do not compare those raw magnitudes directly.

`results/episodes.csv`, `snapshots.csv`, `branches.csv`, and `transitions.parquet` are linked by run, trajectory, checkpoint and snapshot IDs. The 40 main snapshots are in `results/snapshots/`. Original trajectories use a null snapshot ID because they are not branches. Per-transition policy action is the SAC actor's squashed [-1, 1] output; env action is SB3's unscaled, clipped [-2, 2] torque. The logged policy input is the raw float32 observation: neither selected checkpoint uses VecNormalize. Both deterministic agents are loaded on CPU, with one Torch thread.

The adapter captures a float64 copy of `state`, the numpy bit-generator state, `last_u`, raw observation, `TimeLimit._elapsed_steps` and `_max_episode_steps`, `OrderEnforcing` flags, and `PassiveEnvChecker` flags. It refuses unrecognized wrappers. On restore it does not call reset and returns the saved raw observation for the recipient. Static Pendulum parameters, render objects, action/observation spaces and cached specs are not restored: the same pinned `gym.make` construction supplies them; rendering is not used. Action-space RNG is not used by deterministic policies. JSON snapshots include a content-derived ID and integrity check. The fidelity subprocess creates a fresh environment without reset and loads each snapshot from disk. Its logs compare observations, physical states, actions, raw rewards, termination/truncation flags and elapsed steps; wall-clock durations are recorded separately, not expected to be equal.

`results/tables/` includes individual standalone returns, paired seed differences, branch summaries and 95% percentile bootstrap intervals. `results/figures/` contains heatmaps, a paired seed plot and traces for seeds 0 and 1. Bootstrap draws use seed 238228 and 2,000 resamples of the **ten reset-seed blocks**: the same seed indices select all rows of each block. Ten seeds provide limited coverage; these intervals describe variation over this particular reset-seed design. No hypothesis tests or success criteria are used.

## Attribution

The relay procedure combines standard components; these works are context rather than claims that they ran this exact experiment.

- Brockman et al. (2016), [OpenAI Gym](https://arxiv.org/abs/1606.01540); this experiment uses Gymnasium 0.29.1.
- Raffin et al. (2021), [Stable-Baselines3](https://jmlr.org/papers/v22/20-1364.html); checkpoint metadata comes from RL Zoo model cards linked in the inventory; see also the [RL Zoo releases](https://github.com/DLR-RM/rl-baselines3-zoo/releases).
- Nair et al. (2015), [Massively Parallel Methods for Deep Reinforcement Learning](https://arxiv.org/abs/1507.04296), for evaluation from externally supplied starts; the starts here are agent-generated rather than human-generated.
- Hu et al. (2020), [Other-Play](https://arxiv.org/abs/2003.02979), for an agent-pair matrix presentation, not the same setting.
- Ross et al. (2011), [DAgger](https://proceedings.mlr.press/v15/ross11a.html), for context on policy-induced state distributions.
- Agarwal et al. (2021), [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), for uncertainty-aware reporting. Our actual procedure is the seed-block percentile bootstrap described above, not a claim to reproduce that paper's full evaluation methodology.
