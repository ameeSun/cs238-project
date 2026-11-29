# Why seed 0 performs poorly in waiting states

**Seed 0 can get stuck choosing a non-serving action on an unchanged screen. Its low evaluation exploration rate makes escape slow.** This is a directly reproduced behavior of the frozen checkpoint under the upstream evaluation protocol; it is not evidence that the handoff implementation corrupts observations.

These are exploratory diagnostic probes on the 82 seed-0 waiting states from the [controlled launch study](breakout-controlled-launch-report.md). They explain the observed failure at these states; they do not establish why optimization produced these particular network weights or a general failure of DQN.

## Reproduced behavior

Restore every saved state with the validated seeded action replay, preserving sticky actions, observation stack, counters, and randomness. Run each frozen controller greedily for 200 decisions or termination. Every state has an absent ball before the probe.

| Controller/intervention | States | Served within next 200 greedy decisions |
| --- | ---: | ---: |
| Seed 0 from original state | 82 | **0** |
| Seed 2 from same original state | 82 | **81** |
| 20 requested LEFT decisions, then seed 0 | 82 | **66** |
| 20 requested RIGHT decisions, then seed 0 | 82 | **0** |
| 20 requested NOOP decisions, then seed 0 | 82 | **0** |
| One requested LEFT decision, then seed 0 | 82 | **0** |

The intervention prefixes contain no FIRE; each is checked to preserve ball absence, reward, and lives. The 200-decision continuation begins after the prefix, so the comparisons with LEFT/RIGHT/NOOP all have the same extra decision count. Sticky actions can prevent a single requested LEFT from immediately moving the paddle. The 20-LEFT intervention changes both paddle location and observation history; its effect cannot be attributed to position alone.

For the original seed-0 continuations, **every one of the 82 observation tensors stays byte-for-byte identical throughout all 200 decisions**. In 79 states, seed 0 keeps requesting RIGHT with the paddle at the right limit; in three, it keeps requesting NOOP. FIRE is the lowest-valued action in 79/82 states. Seed 2 initially chooses LEFT in all 82 states and usually serves after six decisions. Its one failure to serve within 200 decisions is retained (`seed0-50069`).

This is a repeated-input action loop: the frozen feed-forward network receives the same image stack, chooses the same non-serving action, and keeps receiving that image stack. The short probe does not claim that every hidden emulator variable is constant or prove infinite waiting beyond the episode limit.

## What the network prefers

For the representative case selected by lowest case ID (`seed0-50000`), seed 0 assigns:

| Action | Predicted Q |
| --- | ---: |
| NOOP | 3.165808 |
| FIRE | 3.149949 |
| RIGHT | **3.168636** |
| LEFT | 3.152662 |

The RIGHT-versus-FIRE gap is only 0.018687, but argmax still chooses RIGHT at zero exploration. Across all 82 original states, the best-action advantage over FIRE ranges from 0.005127 to 0.028408. These are within-network preferences, not calibrated estimates of actual score or quantities to compare across networks.

A real-action paddle sweep from the representative state shows that seed 0 **can** rank FIRE first in some moving-paddle contexts. Moving left for 20 decisions and releasing control to seed 0 lets it serve in 66 states. Seed 0 has not simply lost the FIRE output or the ability to act once play starts. However, the sweep and the intervention jointly vary paddle position and motion history, and 16 cases still fail to serve within the probe horizon.

## Actual exploration replay

Replay the original ε=0.001 natural seed-0 continuations up to their first detected active ball, or the original 1,000-decision horizon. The diagnostic calls upstream `_epsilon_greedy` with the original restored Torch RNG state, checks every requested action against the recorded action, and verifies every resulting observation hash, reward, termination flag, frame counter, and life count. Identical observation tensors reuse cached frozen-network Q outputs; exploration RNG draws are never skipped.

Across **72,668 verified decisions**, 20/82 states launch within the horizon. **All 20 first FIRE actions come from exploration; none comes from greedy selection.** At those actions, the greedy choice would have been RIGHT. The other 62 cases remain unlaunched after all 1,000 decisions. The median first FIRE among the 20 observed events is 597.5 decisions; this conditional median is not an estimate of the uncensored median waiting time.

The [pinned upstream action rule](https://github.com/floringogianu/atari-agents/blob/263f877a3a77b37481af657415e53fa694035726/play.py) explores with probability ε and samples uniformly from four actions. If greedy behavior remains non-serving, an exploratory FIRE therefore has probability 0.001/4 = 0.00025 per decision: an idealized mean wait of **4,000 decisions**, or 16,000 emulator frames. The chance of at least one such FIRE within 1,000 decisions is about 22.1%. Other exploratory actions can alter later behavior, so this is a calculation for the stated action-selection mechanism, not a fitted model of every trajectory.

## Alternatives checked

- **Inherited frame ordering:** repeating the latest frame or reversing the stack leaves both agents' greedy preferences unchanged in every original state. These stacks are already static. Thus frame ordering does not explain this particular loop.
- **Zero padding:** replacing three frames with zeros changes action preferences but does not make either agent prefer FIRE initially. This is an artificial observation probe, not a valid replacement for the preserved shared history or a tested remedy.
- **Loading/action selection:** independently loading the weights directly into upstream `AtariNet` gives exactly equal Q tensors and identical upstream/runner greedy actions on the representative state for both checkpoints. Strict state-dict loading and verified checkpoint hashes are retained. The environment maps NOOP/FIRE/RIGHT/LEFT to the pinned ROM's verified minimal actions.
- **Upstream reset protocol:** upstream modern evaluation does not automatically serve at reset or after a life loss. We preserve that behavior. Adding an automatic serve would define a separate evaluation condition and would need to be applied to all solo and switching baselines.
- **Training history:** both downloaded checkpoint payloads contain only `step` and `estimator_state`. They do not provide replay buffers, action histories, or optimization traces. The data cannot identify whether training exploration, rare exposure, bootstrapping error, or another learning-history difference produced this local action preference. In particular, they do not prove memorization or that waiting states were absent from training.

The controlled study already supplies the complementary outcome check: common launch raises seed 0's mean continuation from 3.48 to 45.55 points on these states, while seed 2 changes from 43.93 to 42.35. Together, the experiments support a specific serve-handling bottleneck. They do not establish a general disadvantage when controlling another policy's active gameplay states; see the [home-policy analysis](breakout-home-policy-report.md).

## Reproduction

Run in the existing original-dependency Linux image with the licensed ROM and local checkpoint/state files:

```sh
python -m switching.launch_diagnosis --output results/new-launch-diagnosis
python -m switching.launch_diagnosis \
  --audit-records results/breakout-controlled-launch/evaluation/records.jsonl \
  --output results/new-launch-exploration-audit
```

For a minimal symptom check, `python -m switching.launch_diagnosis --check-launch` intentionally exits with `AssertionError: seed0 failed to serve within 30 greedy decisions` for the default saved case. This documents the frozen policy's behavior; it is not a failing software regression to repair by changing its weights or the primary protocol.

The [portable diagnostic data](../data/breakout-launch-diagnosis/bundle.json) retain all 492 probe outcomes, original/model-history Q preferences, a real-action paddle sweep, input identities, dependency versions, and the exploration audit. ROMs and binary state files remain outside Git. The statistical comparison and diagnostic timing tests pass as part of the 52-test Linux suite; typechecking passes. Cite the supplied [`gogianu2022agents` entry](citation.bib) for pretrained agents and upstream evaluation code.
