# Failure analysis and engineering lessons

## Executive finding

The project found a layered reliability problem:

```text
Decodable hidden-state signal
    ≠ stable multi-step routing
    ≠ correct tool-result usage
    ≠ protocol-valid final answer
```

## 1. Representation shift

The probe was trained on single-hop neutral instructions. Multi-step states included completed observations and a different state structure.
Teacher-forced evaluation kept later states available even after a counterfactual earlier routing failure, so the observed degradation was not
caused by the probe corrupting its own prompt. It reflects weak transfer to observation-bearing representations.

## 2. Error accumulation

All three steps required a tool. A single false negative terminated the simulated or live chain, so moderate per-step recall compounded into low
chain success. The live Calculator pilot made this concrete: two executed tools were correct, but direct routing stopped every task.

## 3. Risk-aware override failure

The uncertainty-band extension used a prompt router as a secondary decision. On ToolFailBench:

- It lost 121 rows where the frozen probe had been correct.
- It repaired 48 probe errors.
- False negatives increased more than false positives decreased.
- The preregistered 4:1 cost therefore became worse.

This is a negative result, not a prompt-selection opportunity. The holdout was not reused to choose a new band or prompt.

## 4. Population dependence

The same fixed risk-aware policy improved over the probe on BFCL but worsened on ToolFailBench. This implies that benchmark schema, population,
input representation and failure taxonomy can materially change the observed effect. A pooled cross-benchmark winner would hide that difference.

## 5. Final-answer protocol failure

Oracle routing removed tool-skip and executed all nine arithmetic steps. Nevertheless, all three final answers failed the strict tag parser. This
does not prove hallucination: the persisted public evidence classifies them as format failures because raw model output remains local-only.

## 6. Important engineering failures

Several failures were deliberately preserved rather than erased:

- NumPy/Apple Accelerate warning in the first probe environment
- Official-source transport/download failures
- Materialization validator and schema mismatches
- Mapping-order bug in cross-benchmark verification
- Git SHA-1 versus content SHA-256 confusion in a recovery verifier
- Docker context whitelist accidentally including large local roots
- LangGraph dependency invoked from the wrong environment
- Tokenizer parallelism warning after fork in final-answer V1

Each correction used a new contract or namespace and kept the original marker/artifact state.

## 7. Lessons

1. High AUROC does not guarantee robust Agent behavior.
2. Routing accuracy, tool correctness and final-answer correctness need separate metrics.
3. Fixed denominators must include null, skipped and unattempted states where specified.
4. A result file is not accepted until verification and replay pass.
5. Reproducibility is an artifact lifecycle, not only a random seed.
6. Negative results are useful when the mechanism and scientific boundary are explicit.

## 8. Proposed follow-ups, not adopted fixes

- Train or calibrate representations on observation-bearing states.
- Evaluate predeclared fallback/abstention policies on new data.
- Test final-answer protocols on a larger independent population.
- Extend bounded live tools to CodeExecutor and Retriever environments.

These are future experiments, not retroactive fixes to the reported results.
