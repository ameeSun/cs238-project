# CS238 Project: Policy Handoff Experiments

## CS238 Project: Pendulum Policy Handoffs

How does a reinforcement learning policy continue from a state reached by another policy? In this experiment, two pretrained Soft Actor-Critic policies each ran `Pendulum-v1` episodes from the same ten reset seeds. Both policies then continued from each simulator state saved after steps 25 and 150. The experiment recorded 20 original episodes, 40 snapshots, 80 continuations, and 13,000 transitions.

The policies averaged −131.17 and −132.74 on their standalone episodes. Relative to the original donor's continuation from the same state, switching from A to B changed mean return by −0.151 after step 25 and −0.054 after step 150. Switching from B to A changed it by +0.109 and +0.055, respectively. A separate restoration check reproduced all 1,350 transitions when the donor resumed its own saved state. The two policies have different weights, but conflicting seed metadata leave their independent training unconfirmed.

- [Experiment setup and reproduction commands](handoff/README.md)
- [Observations and limitations](handoff/observations.md)
- [Results index](handoff/results/README.md) with raw data, tables, figures, and restoration diagnostics
- [Evaluation code](handoff/src/) and [state adapter tests](handoff/tests/)

---

## Frozen-policy Atari handoff study

Evaluate how frozen modern DQN policies perform after a controller handoff. The primary experiment compares two continuations from the same saved state at tau=1,000 decisions for H=1,000 decisions. No new RL training is performed. The immediate Breakout study tests the existing three policies without asserting equal skill; the original score-matched study remains a separate scope.

Implementation and methods are in [the spec](docs/frozen-policy-evaluation-spec.md) and [methods/status](docs/methods-and-status.md). **The 600-attempt Breakout handoff study is complete.** It does not establish a general switching penalty: two directions improved continuation returns, and four negative estimates remained uncertain. See [the directional results and intervals](docs/breakout-directional-report.md) and [the earlier calibration report](docs/breakout-calibration-report.md). The protocol was frozen before inspecting different-policy outcomes.

### Directional handoff study

The current question is whether replacing one existing policy with another changes continuation reward. It does not require an equal-skill claim. The frozen protocol tests all six directions among three training seeds, with 100 source attempts per direction at tau=H=1,000 decisions and epsilon=0.001. It reports eligibility, each directional effect, six-comparison Bonferroni-adjusted bootstrap intervals, and a dependence-preserving secondary aggregate.

Native ALE 0.7.4 snapshots omit sticky-action history. The validated restoration method recreates the exact seeded environment and replays its requested-action prefix, then asserts emulator/RNG, observation, and counter equality. All 29 eligible fresh identical-copy controls reproduced full trajectories exactly. Earlier native-clone control failures are retained as invalid diagnostic evidence; solo calibration is unaffected. See [ADR 0004](docs/adr/0004-reconstruct-sticky-state-from-seeded-action-history.md).

```sh
bash scripts/linux.sh analyze-directional \
  --preregistration configs/breakout-directional-preregistration-v2.json \
  --main-run results/breakout-directional-v2 \
  --control-run results/breakout-directional-controls-v2 \
  --output results/breakout-directional-analysis-v2 --plots
```

Full trace audits require the local ignored run directories. Output directories must be new. The numerical summary bundle can be reproduced separately without ROMs or checkpoints.

```sh
python3 -m switching reproduce-directional --bundle data/breakout-directional
```

### Full-game follow-up

The [full-game and matching follow-up](docs/breakout-followup-protocol.md) completed 1,000 calibration and 1,000 final episodes. None of the 12 adjusted full-game comparisons established a gain or loss. Solo-score equivalence was not established, so the conditional matched-policy handoffs were skipped.

The [action-disagreement and game-state analysis](docs/breakout-state-analysis.md) replays the existing checkpoints and traces. It finds substantial state-dependent disagreement and an exploratory association between seed-0 → seed-2 gains and escaping stationary zero-score behavior. The report includes state strata, requested-FIRE/reward diagnostics, figures, and a portable numerical-reproduction bundle.

The subsequent [controlled launch-state study](docs/breakout-controlled-launch-report.md) is complete. On 82 fresh seed-0 waiting states, common launch normalization reduced the handoff advantage by 43.65 points (adjusted interval 30.55–58.94). The active-scoring disadvantage remains inconclusive. The report includes state-bank coverage, all ten prespecified comparisons, verification, and report-ready LaTeX.

The [home-policy analysis](docs/breakout-home-policy-report.md) explicitly estimates the source-policy × continuation-policy matrix. It does not establish mutual home-policy advantage: launch/progress matching leaves only three seed-0 episodes in shared strata, with no adequately supported matched comparison.

The [seed-0 launch diagnosis](docs/breakout-seed0-launch-diagnosis.md) reproduces a stationary non-serving action loop in all 82 saved waiting states. Replaying the original exploration draws shows that all 20 observed serves within 1,000 decisions began with an exploratory FIRE; moving the paddle left lets the greedy policy serve in many cases.

The [fresh active-play equivalence study](docs/breakout-equivalence-report.md) is complete: 460 fresh paired states with identical automatic serve handling produced mean returns 76.43 (seed 0) and 70.32 (seed 2). The paired difference was +6.11, with 95% interval [0.48, 11.75], so equivalence within the prespecified ±10 points was **not established**. All four identical-copy controls passed. The report includes source-specific effects, the frozen protocol, a figure, and a portable reproduction bundle.

The [serve-controlled full-game switching study](docs/breakout-serve-frequency-report.md) is complete: 1,000 episodes over 100 matched seed blocks passed full trace and serving audits. Switching means were 215.38, 211.28, 168.22, and 187.30 at K=1,10,100,1000, against solo means 203.82 and 188.75. The fast-switching advantage persists descriptively, but all twelve adjusted contrast intervals include zero. The report includes individual solo comparisons, a frequency curve, handoff coverage, and portable reproduction data.

An [exploratory trajectory inspection](docs/breakout-frequency-inspection.md) exactly replayed all 1,610,446 recorded decisions. K=1 produced more paddle movement and reversals, with modestly higher recovery and longer games. These associations do not establish a mechanism or confirm a switching benefit. The report includes life-loss timing, same-observation action disagreement, figures, and illustrative emulator clips.

The subsequent [fresh matched-state recovery study](docs/breakout-recovery-report.md) tested 200 saved approaches with six continuations each. Recovery was 96.0% for seed 0, 88.0% for seed 2, and 92.5% for K=1 averaged across starting orders. K=1 did not establish better recovery than both solos under the frozen two-comparison analysis. All 40 identical-copy comparisons and the 1,200-branch trace audit passed.

The [three-policy recovery panel](docs/breakout-recovery-panel-report.md) adds seed 1 and tests all three pairs on 300 fresh source states, with 3,300 audited continuations. No pair established better K=1 recovery than both constituent solos. For pair 0–1, switching reduced recovery relative to seed 0 by 6.25 percentage points (six-comparison adjusted interval −11.25 to −1.25), while improving over seed 1. Constituent recovery ability differs substantially, so this does not isolate incompatibility between equally capable agents. All 60 identical-policy comparisons and 93 Linux tests passed.

The [Seaquest pilot](docs/seaquest-pilot-report.md) is complete: 25 solo episodes per modern-DQN seed produced means 4864.0, 6342.4, and 7612.8. All three passed the operational readiness screen, all twelve identical-policy handoff controls and three snapshot tests passed, and all 75 episode traces were audited. A versioned oxygen-display check handles the bar's dark warning phase and matched all 8,384 sampled frames during exact replay. The pilot establishes usable baselines, not a Seaquest switching effect or skill equivalence; a fresh-seed next-stage outline is retained separately.

The [fresh-seed Seaquest switching study](docs/seaquest-switching-report.md) is complete: 1,500 full games cover all three pairs at K=1,10,100,1000, alongside 300 attempted source states with three continuations per eligible state. The prespecified adjusted intervals support lower switching returns in 19/24 contrasts against individual solos and negative continuation effects in 2/6 directions. The report includes all effects and intervals, eligibility, oxygen-context descriptions, frequency curves, directional matrices and verified illustrative clips. All 24 periodic copy controls, six mid-game copy comparisons, six durable replays and 108 Linux tests passed. The agents' solo abilities differ; these results do not establish incompatibility between equally skilled policies or memorization.

The [exploratory Seaquest frequency investigation](docs/seaquest-frequency-inspection.md) exactly replays 900 existing episodes and 2,272,681 decisions. K=1 gives longer mean games for every pair, but its scoring-efficiency loss dominates with seed 0. Seed 0 often collects a full diver load, while seeds 1 and 2 show different scoring behavior; shared-input action checks reveal more vertical opposition in the seed-0 pairs. This supports a strategy-interference hypothesis without proving a causal mechanism. The report includes direct exploratory frequency contrasts, verified HUD measurements, a shared-state illustration, and portable numerical reproduction. All 113 Linux tests pass.

The [MsPacman third-game pilot](docs/mspacman-switching-pilot-report.md) is complete: 75 calibration episodes followed by 180 fresh evaluation games. Both K=1 and K=100 switching produced lower mean scores than either constituent solo for all three pairs; all twelve secondary pointwise solo contrasts lie below zero. The primary K1-minus-K100 comparison remains unresolved for every pair under the three-pair adjusted analysis. Solos averaged 4156.0, 4208.5 and 3208.0; switching means ranged from 1853.0 to 2111.0. Both stages passed all 24 identical-copy comparisons, six snapshot replays and independent audits covering 313,581 decisions. The implementation passes 120 Linux tests and mypy across 42 source files. See [calibration](docs/mspacman-calibration-report.md), [the frozen protocol](docs/mspacman-pilot-protocol.md) and [reproduction instructions](docs/mspacman-reproduction.md). This is a small pilot, with descriptive solo comparisons and no skill-equivalence or memorization claim.

The [prospective MsPacman capability follow-up](docs/mspacman-matched-report.md) is complete for seeds 0 and 1. A 600-game assessment narrowly met the predefined ±400-point equivalence criterion: solo-gap 95% interval [-398.10, -13.50]. In 400 independent confirmation games, solo means were 4202.5 and 4281.6, versus 1892.1 at K1 and 1931.9 at K100. Both switching schedules scored below both solos under the five-comparison adjusted analysis, approximately 54–55% below the weaker solo mean. The K1-minus-K100 interval [-216.3, 132.8] remains unresolved. This establishes a shared-control loss for this pair after equivalence within the declared mean-return tolerance; the assessment does not support a tighter ±200-point margin, equal statewise ability or memorization. Both stages passed 24 copy comparisons, six snapshot replays, and audits of all 1000 games / 1,419,456 decisions. All 126 Linux tests and mypy across 43 source files pass. Both stages were frozen before fresh assessment; the pair was selected after the earlier pilot.

The [staged Phase-1 calibration](docs/breakout-staged-phase1-report.md) is complete for the three available modern-DQN policies: 25 fresh solo episodes each gave means 181.44, 196.72, and 177.12, with wide confidence intervals. All 75 episodes and three copy controls passed audit; launch probes and policy characteristics are retained. The five-policy target needs two more compatible independent runs. The [staged protocol](docs/breakout-staged-protocol.md) and [Phase-2 outline](configs/breakout-staged-phase2-outline.json) specify exactly 4,000 switching episodes plus 500 reusable solo references for five policies, with execution disabled pending cohort completion.

The [additional-checkpoint acquisition audit](docs/additional-dqn-source-research.md) found no two verified compatible additions in the checked public sources. The complete publisher inventory contains only modern-DQN runs 0–2; other documented DQN releases differ in training protocol or have inaccessible artifacts. No candidate weights were admitted and no training was started. A [maintainer request](docs/additional-dqn-author-request.md) is drafted but has not been sent.

### Prepared Linux runtime

The local `atari-study` Colima profile runs an isolated Linux VM using 2 CPUs and 4 GiB RAM. Its Docker context is `colima-atari-study`; the default context is unchanged. The image `cs238-atari:modern` uses Linux/amd64 under existing Rosetta support and passes the dependency import checks, including OpenCV. Python is 3.9.25 and Torch is the 1.11.0 CPU build; this is compatible with the original version families, not a reproduction of the original Python patch level or CUDA build. See [the Linux compatibility report](docs/compatibility-linux.json).

The three final step-50000000 Breakout checkpoints have been retrieved and hash-verified; [the candidate manifest](configs/checkpoints.json) records their provenance. They are candidates, not yet score-matched agents. Binary weights and ROMs are ignored by Git and excluded from Docker builds.

```sh
## Start the prepared profile if it is stopped.
colima start atari-study
bash scripts/linux.sh doctor
bash scripts/linux.sh validate --manifest configs/checkpoints.json --output results/validation
bash scripts/linux.sh run --manifest configs/checkpoints.json --config configs/breakout-pilot.json --output results/pilot
```

This workspace has the authorized ROM installed locally. Fresh checkouts need a licensed ROM at `roms/breakout.bin`; ALE discovers that directory through `ALE_PY_ROM_DIR`. AutoROM requires confirmation of ROM license ownership and agreement not to distribute the ROMs. ROM binaries remain excluded from Git and Docker images.

To rebuild on another compatible Docker host, run `docker build --platform linux/amd64 -t cs238-atari:modern .`. The Linux launcher is offline and limits each evaluation container to 2 CPUs and 3 GiB RAM. Set `ATARI_DOCKER_CONTEXT` if using another Docker context. Stop the local VM with `colima stop atari-study` when finished.

### Environment and checks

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

### Checkpoints and pilot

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

### Original score-matched scope: calibration, selection, and final plan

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

### Analysis and example videos

```sh
.venv/bin/python -m pip install -e '.[plots]'
.venv/bin/python -m switching analyze --records results/calibration/records.jsonl results/final/records.jsonl --output results/analysis --plots
.venv/bin/python -m switching video --run results/final --episode EPISODE_ID_FROM_EXAMPLES_JSON --branch handoff --output results/example.mp4
```

Generic `analyze` writes JSON/CSV summaries, source-episode bootstrap intervals, eligibility rates, observation diagnostics, and explicit example-selection records. Figures are standalone PNG/PDF switching-frequency curves and source/receiver matrices. Its intervals are **pointwise descriptive**. The dedicated `analyze-directional` command additionally implements the frozen six-comparison adjustment described above. Single-source-episode intervals are omitted. Add `--references references.json` to generic analysis with a positive score per game for normalized results.

Videos replay saved requested actions and verify observations, rewards, and termination against the original trace. They require trace logging and matching ROM/environment settings. Largest observed losses/gains are labeled descriptive extremes. Visitation mismatch uses receiving-agent calibration solo observations and does not prove absence from training. Three training seeds limit generalization; pairs sharing an agent are dependent.

### Provenance

Each run writes its configuration, seeds, project revision/dirty status, upstream source hashes, checkpoint hashes, dependencies, ROM hash, action mapping, environment settings, status, and result-file hash. Full traces distinguish agent decisions from emulator frames and record requested actions, rewards, lives, controllers, handoffs, and termination reasons. ALE's frame-limit/game-over ambiguity at the cap is recorded explicitly. Runs are single-process and single-threaded because upstream action selection uses global Torch RNG state.

Pretrained policies and upstream components: [Atari Agents](https://github.com/floringogianu/atari-agents), cited using its supplied [`gogianu2022agents` entry](docs/citation.bib).
