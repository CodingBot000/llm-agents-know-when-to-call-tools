# Main project timeline

This timeline compresses 133 internal Main history entries into externally reviewable milestones. Commit hashes refer to the public Git history.

## 1. Research framing and repository foundation

- Defined the learning-oriented, stage-by-stage workflow.
- Analyzed the paper, official code, dataset schema and reproduction risks.
- Created the modular repository skeleton and pinned Python runtime.

Outcome: the project was framed as an independent reproduction rather than an official-code copy.

## 2. Dataset and model provenance

- Pinned the When2Tool dataset revision and local selection protocol.
- Pinned Qwen3-1.7B model revision, file inventory and license notice.
- Verified tokenizer, model placement and MPS forward behavior.

Outcome: data/model identity became executable evidence rather than a prose assumption.

## 3. Behavioral labels and hidden features

- Defined model-adaptive no-tool labels with explicit null handling.
- Materialized full label and hidden-state artifacts through resumable shards.
- Preserved warning/crash states and published raw-free manifests only after strict verification.

Outcome: 29-layer × 2,048-dimensional final-token representations were available for leakage-free probing.

## 4. Linear probe

- Preregistered train/validation roles and six regularization candidates.
- Diagnosed the first numerical environment warning instead of ignoring it.
- Created a NumPy-only corrected environment and trained the frozen probe.

Outcome: validation AUROC `0.931069658992`; selected candidate was frozen before test use.

## 5. One-shot independent test

- Fixed official-test source acquisition, labels, features and readiness in separate commits.
- Applied the saved probe without refit.
- Verified aggregate evidence and saved-parameter replay.

Outcome: AUROC `0.918069930256`, accuracy `0.842266462481`, coverage `0.870666666667` under the independent local protocol.

## 6. Routing baselines

- Implemented native tool-choice, prompt router and frozen probe router.
- Compared them on same-row validation denominators.
- Added a bounded Counting action pilot.

Outcome: the probe led validation balanced accuracy, while task success still depended on downstream tool behavior.

## 7. Threshold and LangGraph workflow

- Reported all 11 threshold points without selecting a post-hoc winner.
- Connected the previously frozen `0.5` threshold to direct/tool/fallback LangGraph paths.
- Distinguished orchestration replay from a new performance estimate.

## 8. Multi-step evaluation

- Indexed the fixed multi-hop source.
- Materialized 1,350 teacher-forced states across 450 chains.
- Applied the frozen single-hop probe without retraining.

Outcome: step recall `0.281481481481`; chain success `0.026666666667`.

## 9. ToolFailBench external validation

- Pinned ToolFailBench source and population.
- Ran a 40-row routing pilot followed by a 959-row fixed holdout.
- Preserved null and assigned-task denominators.

Outcome: frozen probe accuracy `0.888425443170`; risk-aware extension was worse at `0.812304483837`.

## 10. Evaluation catalog and failure analysis

- Standardized provenance, population, scientific role and metrics across experiments.
- Published a raw-free failure taxonomy and representative categorical cases.
- Avoided a cross-population leaderboard.

## 11. Observability and engineering completion

- Added explicit RSS/VSZ/peak/physical-memory accounting.
- Implemented private Agent trace schema, validator and no-clobber storage.
- Added explicit portable CI boundary and pinned Docker build/run verification.

Outcome: clean-checkout verification and local Docker evidence were reproducible without raw experiment artifacts.

## 12. Final bounded diagnostic

- Executed actual Calculator tools under a frozen multi-step route.
- Observed task `0/3` despite tool correctness `2/2`.
- Used an Oracle-route control to isolate final-answer generation.
- Preserved a tokenizer-warning V1 failure and ran a warning-corrected V2.

Outcome: final answer exact `0/3`, strict format failure `3/3`. The project closed without post-hoc prompt repair.

## 13. Closeout

- Marked the repository `complete-with-declared-limitations`.
- Separated Main work from Optional extensions.
- Kept unexecuted full-grid and cross-environment work as future research rather than expanding the completion target.
