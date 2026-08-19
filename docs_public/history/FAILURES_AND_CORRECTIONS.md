# Failures and corrections

The project treats a failed attempt as evidence. A correction receives a new contract/version; the original marker and output are not silently
deleted or retried.

## Correction pattern

```text
Failure observed
→ defining operation stops
→ original state preserved
→ root cause classified
→ smallest allowed correction preregistered
→ corrected runner tested synthetically
→ new namespace/version executed once
→ structural verify and strict replay
```

## Major incidents

### 1. Probe numerical warning

- Symptom: NumPy/Apple Accelerate warning in the first probe runtime.
- Decision: do not accept or retry the same environment.
- Correction: create a NumPy-only V2 environment while preserving all other scientific settings.
- Lesson: warnings can identify an uncontrolled numerical variable even when a command exits successfully.

### 2. Official source acquisition failures

- Symptom: transport and cached-source assumptions failed during official-test acquisition.
- Correction: separate source preflight, HTTP behavior, index creation and downstream materialization into independently committed contracts.
- Lesson: source access is part of the experiment protocol.

### 3. Materialization schema mismatch

- Symptom: model work completed but an aggregate validator rejected a field/key encoding.
- Correction: preserve generated artifacts and apply a validator-only recovery where the scientific bytes were unchanged.
- Lesson: generation completion and result acceptance are different states.

### 4. Threshold runner adapter error

- Symptom: the first threshold transaction failed after its marker because execution anchors were passed with the wrong shape.
- Correction: V2 changed only the adapter handoff; threshold grid, probability source and metric remained fixed.

### 5. Cross-benchmark mapping-order verifier

- Symptom: source mappings had identical keys and hashes but different insertion order.
- Correction: V2 ignored mapping order while retaining exact key set and per-key hashes.
- Lesson: JSON object order should not become scientific meaning accidentally.

### 6. Git hash-algorithm confusion

- Symptom: a recovery verifier applied a 64-hex SHA-256 validator to 40-hex Git object IDs.
- Correction: distinguish Git SHA-1 object identity from content SHA-256 without changing the saved result.

### 7. Docker context leak

- Symptom: the first Docker build context grew beyond 3.86GB because parent directories were re-included too broadly.
- Correction: re-exclude children immediately after parent traversal, then allow only explicit subtrees.
- Result: corrected context 8.58MB; build/runtime portable checks passed.

### 8. Historical Docker evidence test

- Symptom: a test compared historical source hashes with files from a newer checkout.
- Correction: verify historical Git blobs when available and keep exact recorded mappings for clean exports.

### 9. LangGraph environment mismatch

- Symptom: an integration runner was imported from the root environment, which intentionally did not include LangGraph.
- Correction: anchor and use the isolated workflow environment; no production operation had started.

### 10. Post-production trace-root assumption

- Symptom: a synthetic adapter test assumed the production trace root would remain absent forever.
- Correction: assert that synthetic calls do not mutate the existing inventory, whether the root exists or not.

### 11. Final-answer tokenizer warning

- Symptom: the first final-answer run produced tokenizer parallelism warnings after fork.
- Decision: reject the result despite exit code zero and preserve it as unverified local output.
- Correction: V2 set `TOKENIZERS_PARALLELISM=false` before tokenizer use; prompt, parser, model and metrics were unchanged.
- Result: warning-free V2 completed and verified.

## What was intentionally not “fixed”

- The negative risk-aware holdout result
- The low multi-step chain success
- The live routing failures
- The strict final-answer format failures

Changing thresholds, prompts or parsers after seeing these results would answer a different question and introduce selection bias.
