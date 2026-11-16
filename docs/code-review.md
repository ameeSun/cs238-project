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

Outstanding study deliverables are explicitly separate from implementation defects. At the initial implementation review, real-ALE validation and 75 standalone calibration episodes were complete; checkpoint selection and final switching experiments still required frozen analysis/resource settings. The Linux environment then passed all dependency imports and all 27 tests, including the original-network test. No fixture or synthetic-observation outcome is reported as a scientific game result. The subsequent directional scope and its completed results are documented below.

Follow-up analysis hardening streams file hashing, retains only needed record kinds during analysis, and streams video selection instead of loading full traces. A saved-run regression test covers record filtering. Analysis of the complete 390.6 MiB calibration trace succeeded within a 3 GiB container, and the portable episode export reproduces its statistics exactly.

Initial findings: Standards 2 heuristic findings, 0 hard breaches; Spec 4 findings, worst severity P1. The reported implementation findings have been addressed; study execution remains subject to the documented gates.

## Directional study: Standards

The independent reviewer checked the non-score-matched scope and seeded-action reconstruction, then reviewed the dedicated directional analyzer before any handoff outcomes were inspected. Two provenance findings were fixed: bind run checkpoint/environment/dependency identities to the frozen inputs, and verify every record's complete seed tuple and attempt identity against the frozen configuration. Regression tests reject changed checkpoints, changed ROM metadata, substituted exploration seeds, and divergent copy observations even when rewards and internal checksums agree. The reviewer rechecked the fixes and found no remaining blocker.

## Directional study: Spec

The independent reviewer checked the revised restoration protocol and six-direction analysis without inspecting outcomes. Two analysis findings were fixed: retain universally ineligible environment-seed blocks in the aggregate bootstrap, and label insufficient-sample intervals unavailable rather than as including zero. The regression locks the planned block count, exact cancellation of dependent opposite effects, and unavailable sparse-data intervals. Per-direction Bonferroni intervals, equal-direction averaging, and source/copy trajectory comparisons were otherwise supported.

Follow-up findings: Standards 2 provenance findings, resolved; Spec 2 inference/reporting findings, resolved. The Linux suite passes all 31 tests, including the mid-game real-ROM restoration regression; typechecking passes. Copy-control scores alone did not detect the native ALE defect, so the corrected study requires exact full-trajectory agreement.

The completed six-direction report received an independent scientific check against the saved numerical results and control audit. All numbers and eligibility counts matched. Wording was refined to distinguish 590 eligible paired comparisons from branch continuations, and variation across reported estimates from an unplanned formal direction contrast. No blocking scientific issue remained. Portable numerical reproduction matches the original Linux analysis exactly; the final Linux test suite and typechecking pass. The result does not establish a general switching penalty: two directions show gains and four negative estimates remain inconclusive.
