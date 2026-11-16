# Implementation review

Fixed point: `2c5f6cf50ae89bab49dea13ce9bca37c85223f24`. Initial implementation reviewed: `39f93a7`. Standards and spec were reviewed independently against `git diff 2c5f6cf...HEAD`; subsequent fixes have regression coverage.

## Standards

Hard breaches: none found in the agent instructions, domain guidance, glossary, or accepted ADRs.

Initial judgment-call findings:

- **Data Clumps / Shotgun Surgery:** study identity drifted between summaries, figures, example selection, and diagnostic reference banks. Reused policy names could combine distinct checkpoint sets. Centralize identities and preserve provenance in derived artifacts.
- **Duplicated Code:** the shared representation's identity was repeated separately from its implementation, permitting future changes to leave stale artifact labels.

Both findings are resolved. A shared `Panel` identity now groups summaries, plots, and examples; diagnostic banks distinguish the receiving checkpoint hash, environment, epsilon, and representation. Representation metadata lives beside its implementation. The independent standards reviewer rechecked these fixes and found no residual issue within that scope.

## Spec

Initial findings:

- **P1 — Uninterrupted reference:** validation restored both compared replay branches, allowing consistently incorrect restoration to pass. The spec requires comparison against uninterrupted control.
- **P1 — Calibration provenance:** standalone scores were grouped by policy name without binding them to current checkpoint hashes, game, and exploration settings. Replacing weights under an existing name could qualify an unevaluated agent.
- **P2 — Pair fallback:** freezing copied aliases for all candidates, while the final gate rejected aliases whose original agent was unselected. A valid matched pair could be blocked by the third candidate's alias.
- **P2 — Diagnostic references:** reference banks used game/controller name alone, pooling different checkpoint revisions and exploration settings and dropping distinguishing provenance.

All four received code fixes and regression tests. Replay now compares an untouched continuation with restored replay, and a separate validation check compares uninterrupted policy control with an actual identical-copy handoff. Final validation requires this evidence. Calibration selection verifies recorded hashes, game, epsilon, and consistent environment settings. Freezing includes only aliases of selected originals. Diagnostic references and output provenance distinguish policies and evaluation settings. Spec fixes were checked with local inspection and regression tests.

Outstanding study deliverables are explicitly separate from implementation defects: real-ALE validation, measured baselines, actual checkpoint selection, final results, and example videos remain pending on a licensed ROM and finalized resource/analysis settings. The prepared Linux environment now passes all dependency imports and all 26 tests, including the original-network test; candidate checkpoints have been retrieved and load successfully. No fixture or synthetic-observation outcome is reported as a scientific game result.

Initial findings: Standards 2 heuristic findings, 0 hard breaches; Spec 4 findings, worst severity P1. The reported implementation findings have been addressed; study execution remains subject to the documented gates.
