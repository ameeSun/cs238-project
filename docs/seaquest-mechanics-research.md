# Seaquest mechanics and measurement evidence

Research date: 2026-12-04. Read-only investigation; no ROMs, weights, frozen modules, configurations, or results changed. Game rules below come from the original Activision manual as preserved by an archive; extractor semantics come from their implementing source and are distinguished from local validation.

## Game rules relevant to a handoff

The manual says oxygen drains underwater; the near-empty alarm gives eight seconds to surface. Exhaustion destroys the submarine and removes a diver. Surfacing with one to five divers removes one; surfacing empty destroys the submarine. Six divers can be collected by contact and returned to the surface for points. Remaining oxygen yields a bonus. Divers begin at 50 points, increasing by 50 per surfacing to 1,000; enemies begin at 20, increasing by 10 after a full six-diver return to 90. Collisions with hostile objects destroy the submarine. After the second full return, a patrol submarine threatens the surface; movement is blocked during oxygen refill. The fleet begins with four submarines. These are manual rules, not locally validated event detectors. [Activision manual, Basics 7–10 and Special Features](https://atariage.com/manual_html_page.php?SoftwareLabelID=424).

Up ascends, down submerges, horizontal inputs change direction/move, and holding fire launches repeated torpedoes. [Activision manual, Basics 8](https://atariage.com/manual_html_page.php?SoftwareLabelID=424).

## Requested actions and time

Seaquest uses all 18 ALE actions. The local [environment probe](seaquest-environment-probe.json) records an identity policy-index-to-ALE-action mapping, four emulator frames per agent decision, 0.25 sticky-action probability, four observation frames, and unclipped reward. [Farama's action table](https://ale.farama.org/environments/seaquest/#actions) gives:

| Index | Action | Index | Action |
| --- | --- | --- | --- |
| 0 | NOOP | 9 | DOWNLEFT |
| 1 | FIRE | 10 | UPFIRE |
| 2 | UP | 11 | RIGHTFIRE |
| 3 | RIGHT | 12 | LEFTFIRE |
| 4 | LEFT | 13 | DOWNFIRE |
| 5 | DOWN | 14 | UPRIGHTFIRE |
| 6 | UPRIGHT | 15 | UPLEFTFIRE |
| 7 | UPLEFT | 16 | DOWNRIGHTFIRE |
| 8 | DOWNRIGHT | 17 | DOWNLEFTFIRE |

The wrapper selects the minimal set at [ale_env.py:110](../third_party/atari-agents/ale_env.py#L110), requests each action up to four times and stops on game over at [ale_env.py:150](../third_party/atari-agents/ale_env.py#L150). A requested upward action therefore does not establish immediate ascent. Sticky history also matters across a handoff: see [ADR 0004](adr/0004-reconstruct-sticky-state-from-seeded-action-history.md).

## RAM: evidence and limits

All indices below are zero-based indices in ALE's 128-byte RAM array. Local extraction occurs at [seaquest_pilot.py:32](../switching/seaquest_pilot.py#L32).

| Measurement | Source support | What is verified locally / still uncertain |
| --- | --- | --- |
| RAM102, oxygen raw | OCAtari sets oxygen-bar width to `min(RAM102,63)` and value to RAM102. | Strong local display validation: 8,384/8,384 sampled images from 75 exactly replayed pilot episodes match the corrected rule. This verifies displayed width, not seconds remaining or cause of death. |
| RAM62, collected divers raw | OCAtari draws up to six collected-diver HUD symbols using `i < RAM62`; its raw extractor calls this `divers_collected`. | Locally logged as raw only. Pickup, successful full deposit, partial-surface loss, and death transitions have no event-level validation established here. A decrease alone does not identify a deposit. |
| RAM70 / RAM97+33, player x/y | OCAtari uses these for player sprite top-left position. | Locally logged, but exact surface-entry/refill boundaries and geometry have no dedicated local validation established here. |
| RAM105, crash raw | OCAtari hides the player for `0 < RAM105 < 15`; a broader `player.crashed = RAM105 > 0` statement is commented out. | Existing local code calls the byte `crash` and excludes every nonzero value from oxygen contexts. That conservative exclusion is a study rule; neither crash cause nor a universal crash flag has been validated. |

Extractor citations: [position and RAM105, lines 245–255](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py#L245-L255), [oxygen and collected-diver HUD, lines 335–349](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py#L335-L349), [raw diver naming, line 445](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py#L445). These mutable upstream sources are evidence of extractor implementation, not an original game RAM specification.

For independent HUD checks, that extractor places collected-diver slot `i` at `(58+8*i,178)` for `i=0..5`, with size `(8,9)` and nominal RGB `(24,26,167)`. Its comment warns that six collected divers blink. [CollectedDiver definition](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py#L187-L196), [slot placement](https://github.com/k4ntz/OC_Atari/blob/master/ocatari/ram/seaquest.py#L342-L349). These dimensions describe object boxes, not solid-color rectangles or a validated pixel detector. No original ROM source implementing RAM62 increments/resets or a surface-transition condition was established here.

The local oxygen rule accepts a contiguous white-or-black remaining segment before depleted brown pixels at RGB row 172, columns 49–111: [seaquest_oxygen.py:9](../switching/seaquest_oxygen.py#L9). The [validation artifact](../data/seaquest-oxygen-validation-v2/validation.json) reports 801 dark-warning samples where the original white-only measurement disagreed. Replay checks observation hashes, rewards, done flags, frames, lives, and RAM102 before comparing pixels: [validate-seaquest-oxygen.py:48](../scripts/validate-seaquest-oxygen.py#L48). This review inspected the existing artifact and code; it did not rerun the cohort.

The frozen low-oxygen context requires raw 1–16, `46 < y <= 141`, and RAM105 zero; normal requires raw 17–64 under the same geometry/crash restrictions: [seaquest_pilot.py:26](../switching/seaquest_pilot.py#L26). Those cutoffs are operational categories. Raw zero can occur at reset/respawn according to the existing [probe interpretation](seaquest-oxygen-validation.json), so zero is not automatically an oxygen emergency.

## Life loss, reward, and interpretation

Current ALE source computes reward from score differences, terminal status from RAM address `0xA3`, and lives from `0xBB + 1`; these correspond to array indices 35 and 59. [ALE Seaquest.cpp, lines 40–48](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/master/src/ale/games/supported/Seaquest.cpp#L40-L48). This is current upstream evidence; the study pins ALE 0.7.4, whose corresponding tagged source was not retrieved in this investigation. Local logging uses `ale.lives()` at [policies.py:128](../switching/policies.py#L128), so prefer its change for an observed life-loss event and do not substitute RAM105.

Research implications, not verified explanations of policy behavior: an upward sequence could be an oxygen rescue, a six-diver return, or movement within combat; a RAM62 drop could represent several distinct events; reward near surfacing can mix score sources; a low-oxygen handoff effect can be confounded by depth, diver load, difficulty, and hostile geometry. Establish deposit/refill/crash event labels with synchronized RGB, RAM transitions, lives, and rewards before making those claims. Existing frozen oxygen contexts and results remain unchanged.

## Progression and reward-histogram limits

The manual distinguishes progression statements: Basics 10 ties the enemy-value increment specifically to surfacing with six divers; Special Features says enemy sharks/submarines accelerate after each round; the designer's tips say every surfacing raises difficulty and the patrol submarine accelerates with progress. Thus surfacing/collection behavior can change future hazards as well as scoring. The manual does not specify an enemy firing-rate schedule or a precise speed increment/trigger implementation. Do not claim these are verified consequences exclusive to full deposits. [Original manual, Scoring, Special Features, and designer tips](https://atariage.com/manual_html_page.php?SoftwareLabelID=424).

The oxygen-remaining bonus is a distinct scoring source from enemy destruction and diver return in [Farama's reward description](https://ale.farama.org/environments/seaquest/#reward). Neither that description nor the manual establishes its exact per-tick award or timing relative to refill animation. ALE's score-difference reward provides no event identifier, and the local wrapper sums as many as four emulator-frame rewards per decision: [Seaquest.cpp:40–44](https://github.com/Farama-Foundation/Arcade-Learning-Environment/blob/master/src/ale/games/supported/Seaquest.cpp#L40-L44), [ale_env.py:150](../third_party/atari-agents/ale_env.py#L150).

Consequently, a 30-point decision while clearly underwater is consistent with destruction of an enemy after its value has increased to 30. It cannot be made solely from a sum of 20-point kills; by contrast 40 or 60 can reflect two or three initial-value kills. This arithmetic does not identify actual event origins: surfacing bonus timing and all score changes during the four-frame interval must be excluded before treating 30 as an enemy-value detector. Reward histograms and six-load proxies support a hypothesis of differing collection/progression behavior; they do not directly measure enemy speed, firing, completed deposits, or explain a survival difference. A conservative report should describe these behaviors as potential contributors to differing encountered difficulty, while retaining the observed return/survival results as separate measurements.
