# Frozen-policy Atari handoff study

Evaluate whether approximately score-matched modern DQN policies lose performance when sharing control. The primary experiment compares two continuations from the same saved state at tau=1,000 decisions for H=1,000 decisions. No new RL training is performed.

Implementation and methods are in [the spec](docs/frozen-policy-evaluation-spec.md) and [methods/status](docs/methods-and-status.md). **Real-ALE validation and 75 Breakout calibration episodes are complete.** See [the calibration report and confidence intervals](docs/breakout-calibration-report.md). Final switching evaluation still requires a frozen matching rule and resource/sample-size plan.

## Prepared Linux runtime

The local `atari-study` Colima profile runs an isolated Linux VM using 2 CPUs and 4 GiB RAM. Its Docker context is `colima-atari-study`; the default context is unchanged. The image `cs238-atari:modern` uses Linux/amd64 under existing Rosetta support and passes the dependency import checks, including OpenCV. Python is 3.9.25 and Torch is the 1.11.0 CPU build; this is compatible with the original version families, not a reproduction of the original Python patch level or CUDA build. See [the Linux compatibility report](docs/compatibility-linux.json).

The three final step-50000000 Breakout checkpoints have been retrieved and hash-verified; [the candidate manifest](configs/checkpoints.json) records their provenance. They are candidates, not yet score-matched agents. Binary weights and ROMs are ignored by Git and excluded from Docker builds.

```sh
# Start the prepared profile if it is stopped.
colima start atari-study
bash scripts/linux.sh doctor
bash scripts/linux.sh validate --manifest configs/checkpoints.json --output results/validation
bash scripts/linux.sh run --manifest configs/checkpoints.json --config configs/breakout-pilot.json --output results/pilot
```

This workspace has the authorized ROM installed locally. Fresh checkouts need a licensed ROM at `roms/breakout.bin`; ALE discovers that directory through `ALE_PY_ROM_DIR`. AutoROM requires confirmation of ROM license ownership and agreement not to distribute the ROMs. ROM binaries remain excluded from Git and Docker images.

To rebuild on another compatible Docker host, run `docker build --platform linux/amd64 -t cs238-atari:modern .`. The Linux launcher is offline and limits each evaluation container to 2 CPUs and 3 GiB RAM. Set `ATARI_DOCKER_CONTEXT` if using another Docker context. Stop the local VM with `colima stop atari-study` when finished.

## Environment and checks

Use Python 3.9. The original dependency versions are pinned; their CUDA-specific upstream build is not assumed equivalent to this CPU execution environment. The core runner/statistics require only the standard library. Real inference requires the optional original environment.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install 'pip==25.2'
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pip install -r requirements-modern.txt
.venv/bin/python -m switching fetch-upstream
.venv/bin/python -m switching doctor
.venv/bin/python -m unittest discover -s tests -t .
.venv/bin/python -m mypy switching
```

Source retrieval uses `gh` and pins atari-agents revision `263f877a3a77b37481af657415e53fa694035726`. Sources remain unmodified under ignored `third_party/`. The optional original-inference test uses synthetic weights and does not require a ROM; it skips when sources/dependencies are absent. Install a licensed ROM through ALE's supported import mechanism, or review AutoROM's license and run AutoROM yourself. `doctor` reports ROM availability.

## Checkpoints and pilot

Start with one consistently selected checkpoint from each modern DQN training seed, rather than treating snapshots of a run as independent agents. Inspect archive headers, then retrieve a named member with HTTP ranges. The tool rejects servers that try to return a full archive and enforces a transfer budget.

```sh
.venv/bin/python -m switching checkpoint https://storage.googleapis.com/bitdefender_ml_artifacts/reinforcement_learning/atari_agents/DQN_modern/Breakout/0.tar
.venv/bin/python -m switching checkpoint https://storage.googleapis.com/bitdefender_ml_artifacts/reinforcement_learning/atari_agents/DQN_modern/Breakout/0.tar --member MEMBER_FROM_LISTING --output checkpoints/Breakout/0/model.gz
```

Repeat only for needed seeds/candidates. Copy `configs/checkpoints.template.json` to `configs/checkpoints.json`; fill actual paths, steps, hashes, and source/member provenance from retrieval. Aliases in the manifest construct separate identical policy objects. The template contains placeholders and is not evidence that checkpoints have been downloaded.

```sh
.venv/bin/python -m switching run --config configs/breakout-pilot.json --manifest configs/checkpoints.json --output results/pilot --max-seconds 600 --max-bytes 268435456
.venv/bin/python -m switching validate --manifest configs/checkpoints.json --output results/validation
```

The pilot records wall time and full-episode decisions per second. Use it to budget the entire condition grid before fixing counts. Defaults cap a pilot/calibration command at ten minutes and 256 MiB of trace data; a cap aborts with a failed run manifest, rather than reporting partial data as completed episodes. Output directories must be new.

## Calibration, selection, and final plan

The following counts and seed ranges are examples, not accepted final study settings. Review the selection rule template and choose its reference score and minimum acceptable solo score. Generate calibration solo conditions, then analyze only completed, hash-verified runs.

```sh
.venv/bin/python -m switching grid --manifest configs/checkpoints.json --split calibration --seed-start 1000 --episodes 25 --output configs/calibration.json
.venv/bin/python -m switching run --manifest configs/checkpoints.json --config configs/calibration.json --output results/calibration --max-seconds 3600
.venv/bin/python -m switching select --manifest configs/checkpoints.json --records results/calibration/records.jsonl --rule configs/selection-rule.json --output results/selection.json
.venv/bin/python -m switching grid --manifest configs/checkpoints.json --selection results/selection.json --split final --seed-start 10000 --episodes 100 --output configs/final.json
```

The final grid includes solos, self-switch controls, directional single handoffs, all six directional paired continuations when three agents match, and balanced periodic/random switching at K=1,10,100,1000. Both starting orientations run per seed for balanced conditions. This can be much more expensive than 100 solo episodes. A matched pair instead of a triple is valid; no match is a reportable outcome. Edit/split the generated grid to prioritize primary conditions before freezing it.

Freeze reviewed choices explicitly. Substitute actual positive numerical limits for the uppercase placeholders:

```sh
.venv/bin/python -m switching freeze --manifest configs/checkpoints.json --selection results/selection.json --validation results/validation/validation.json --configs configs/final.json --practical-loss LOSS_IN_GAME_REWARD --target-ci DESIRED_HALF_WIDTH --max-seconds RUNTIME_LIMIT --max-bytes TRACE_BYTE_LIMIT --output results/plan.json
.venv/bin/python -m switching run --manifest configs/checkpoints.json --config configs/final.json --plan results/plan.json --validation results/validation/validation.json --output results/final
```

Final execution rejects overlapping calibration/final environment seeds, unselected agents, changed checkpoints/configurations/validation reports, an incompatible current environment, or missing real-ALE validation. Caps apply per command when a plan contains several configurations. Keep stopping decisions independent of final effect estimates. Epsilon-zero diagnostics require their own frozen configuration.

## Analysis and example videos

```sh
.venv/bin/python -m pip install -e '.[plots]'
.venv/bin/python -m switching analyze --records results/calibration/records.jsonl results/final/records.jsonl --output results/analysis --plots
.venv/bin/python -m switching video --run results/final --episode EPISODE_ID_FROM_EXAMPLES_JSON --branch handoff --output results/example.mp4
```

Analysis writes JSON/CSV summaries, source-episode bootstrap intervals, eligibility rates, observation diagnostics, and explicit example-selection records. Figures are standalone PNG/PDF switching-frequency curves and source/receiver matrices. Intervals are **pointwise descriptive**, not multiplicity-adjusted confirmatory claims. Single-source-episode intervals are omitted. Add `--references references.json` with a positive score per game for normalized results.

Videos replay saved requested actions and verify observations, rewards, and termination against the original trace. They require trace logging and matching ROM/environment settings. Largest observed losses/gains are labeled descriptive extremes. Visitation mismatch uses receiving-agent calibration solo observations and does not prove absence from training. Three training seeds limit generalization; pairs sharing an agent are dependent.

## Provenance

Each run writes its configuration, seeds, project revision/dirty status, upstream source hashes, checkpoint hashes, dependencies, ROM hash, action mapping, environment settings, status, and result-file hash. Full traces distinguish agent decisions from emulator frames and record requested actions, rewards, lives, controllers, handoffs, and termination reasons. ALE's frame-limit/game-over ambiguity at the cap is recorded explicitly. Runs are single-process and single-threaded because upstream action selection uses global Torch RNG state.

Pretrained policies and upstream components: [Atari Agents](https://github.com/floringogianu/atari-agents), cited using its supplied [`gogianu2022agents` entry](docs/citation.bib).
