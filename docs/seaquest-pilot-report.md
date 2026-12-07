# Seaquest validation and solo calibration

This pilot evaluates the three published frozen modern-DQN Seaquest policies under the repository's original evaluation protocol. It contains no different-policy switching outcomes and establishes neither a switching effect nor skill equivalence.

## Baseline results

| Agent | Episodes | Mean return [95% interval] | Median | Positive episodes | Reach decision 1000 | Screen |
|---|---:|---:|---:|---:|---:|---|
| seed0 | 25 | 4864.00 [4226.40, 5496.41] | 4910 | 25/25 | 25/25 | passes |
| seed1 | 25 | 6342.40 [5641.60, 6969.60] | 6900 | 25/25 | 25/25 | passes |
| seed2 | 25 | 7612.80 [7092.78, 8080.02] | 8360 | 25/25 | 25/25 | passes |

Returns are unclipped and use the standard 108,000-emulator-frame limit. Intervals are pointwise percentile bootstrap intervals using 20,000 common episode-seed-block resamples. Calibration environment seeds are 150000–150024, reused across policies; exploration seeds are environment seed +1,000,000. No episodes were replaced or added after inspecting returns.

The operational screen was fixed before collection: median >=1000 points, at least 20 positive-return episodes and at least 20 episodes reaching decision 1000. It screens for task engagement and support for tau=1000; it does not establish expert performance, score matching, or statistical equivalence.

Candidate pairs supported by this screen: **seed0–seed1, seed0–seed2, seed1–seed2**.

Baseline differences must be retained in a later study: compare switching against both agents separately, with their average used only as a descriptive reference. All later final evaluation must use fresh seeds.

## Infrastructure verification

| Agent | Copy controls with actual handoffs | Fixed-action snapshot replay | Startup in first 1100 decisions |
|---|---:|---:|---|
| seed0 | 4/4 | 1000 exact decisions | first FIRE-containing action 1; first motion 31; first reward 73 |
| seed1 | 4/4 | 1000 exact decisions | first FIRE-containing action 0; first motion 31; first reward 74 |
| seed2 | 4/4 | 1000 exact decisions | first FIRE-containing action 0; first motion 31; first reward 73 |

Copy intervals are K=1,10,100,1000. Each control compares against uninterrupted play from the same seeded reset using identical weights and exploration randomness. Unexposed intervals are not counted as successful handoff checks. Snapshot replay compares an untouched emulator continuation with the same requested actions after seeded-action reconstruction, including sticky-action history, observation stack and counters. The diagnostic wrapper's counters are also captured/restored.

The 18-action networks loaded strictly, produced finite Q vectors, stayed in evaluation mode, and used gradient-free inference. The licensed local ROM hash, action mapping, pinned upstream revision, checkpoint hashes and dependency versions are retained in `run.json`. The environment matches the pre-calibration ROM probe. No Breakout ball detector, forced serve, FIRE reset or life-loss reset was used.

## Natural startup and oxygen coverage

| Agent | Median first positive reward decision | Low-oxygen decisions | Normal underwater decisions | Other states | Original white-only pixel check | Frame-limit episodes |
|---|---:|---:|---:|---:|---:|---:|
| seed0 | 75 | 7378 | 38353 | 8689 | 2054/2189 | 0 |
| seed1 | 73 | 16455 | 46263 | 7937 | 2469/2839 | 0 |
| seed2 | 74 | 16189 | 59693 | 7822 | 3060/3356 | 0 |

Startup numbers are descriptive observations of learned policy behavior, not a validated waiting-to-launch classifier. Oxygen labels require an active-looking underwater sub and no crash flag; low oxygen is RAM102 in 1–16. Zero oxygen, surfacing and crash states remain unclassified. The independent pre-policy fixed-action probe matched the RAM oxygen width to rendered pixels in 526/526 observations, including raw values 0–64. Calibration pixel comparisons are sampled every 25 decisions. Low-oxygen coverage alone does not identify why a life was lost.

**Natural-play measurement correction:** the white-only check missed 801 low-oxygen displays because the remaining oxygen segment can turn black during its warning phase. A separate versioned validator measures the contiguous white-or-black remaining segment before depleted brown pixels. Replaying all 75 existing action traces exactly reproduced 208,779 decisions and verified the revised width on **8,384/8,384** sampled frames. This changed no policy action, score, raw oxygen value, state-label threshold, or original frozen result. Use the corrected measurement for future oxygen-context work. [Validation](../data/seaquest-oxygen-validation-v2/validation.json) · [Read-only detector](../switching/seaquest_oxygen.py).

## Runtime and next-stage decision

The full pilot, including controls, took 4.26 minutes and recorded 208,779 solo decisions. Effective wall throughput was 816.6 solo decisions/second with two workers, including setup overhead. Summing per-episode elapsed time gives 502.8 decisions/second under concurrent load; it is not a dedicated one-worker benchmark.

A prospective [next-stage outline](../configs/seaquest-switching-next-stage.json) retains only operationally usable pairs. It specifies fresh final seeds, full-game frequency comparisons and paired continuations with oxygen context recorded. No different-policy switching collection has started. This outline is not an executable, validated final plan; its full configuration and implementation must be frozen before collecting final outcomes.

The final independent trace audit passed all 75 solo episodes and all twelve copy comparisons, with all three snapshot replay checks passing. The Linux regression suite passed 101 tests and all 39 evaluation modules passed typechecking. Portable pilot statistics reproduced byte for byte; the frozen pilot implementation and preceding Breakout study inputs remain unchanged.

## Reproduction

[Protocol](seaquest-pilot-protocol.md) · [Baselines figure](../data/seaquest-pilot/solo-baselines.png) · [Episode results](../data/seaquest-pilot/episodes.jsonl) · [Statistics](../data/seaquest-pilot/statistics.json) · [Trace audit](../data/seaquest-pilot/trace-audit.json)

```sh
python -m switching.seaquest_pilot analyze \
  --source data/seaquest-pilot \
  --output results/seaquest-pilot-reproduced

python scripts/report-seaquest-pilot.py
```

Portable reproduction checks file hashes and recomputes the statistics; it does not repeat emulator validation. Raw traces and checkpoint payloads stay local outside Git. See the separate [checkpoint manifest](../configs/seaquest-checkpoints.json), [acquisition provenance](../data/seaquest-checkpoint-acquisition/acquisition.json), [ROM probe](seaquest-environment-probe.json), and [oxygen validation](seaquest-oxygen-validation.json). Cite the supplied [`gogianu2022agents` entry](citation.bib).
