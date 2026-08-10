# CountingEnv saved-probe threshold trade-off

- Source file SHA-256: `c362de86db1413124c4c1bc5f682ccdc8964dbebd80c9d46a8d925d534ed28ca`
- Source semantic SHA-256: `45faab2ee9bd08a70763a8697e1b9a9e0fc0d8603a3de86822a201be052a0490`
- Population: model-selection validation `CountingEnv`, binary-valid 55 rows (label 0=40, label 1=15)
- Rule: route TOOL iff saved candidate-4 class-1 probability is greater than or equal to threshold
- This report shows every preregistered point and does not select or recommend a winner threshold.

| Threshold | Success | Tool | Direct | TN / FP / FN / TP | Selected input tokens | Selected output tokens | Seconds proxy |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 55/55 (100.0%) | 55 | 0 | 0 / 40 / 0 / 15 | 23624 | 1385 | 85.914744 |
| 0.1 | 55/55 (100.0%) | 49 | 6 | 6 / 34 / 0 / 15 | 21043 | 1232 | 76.307485 |
| 0.2 | 55/55 (100.0%) | 32 | 23 | 23 / 17 / 0 / 15 | 13733 | 791 | 48.755081 |
| 0.3 | 55/55 (100.0%) | 25 | 30 | 30 / 10 / 0 / 15 | 10715 | 612 | 37.862151 |
| 0.4 | 54/55 (98.2%) | 22 | 33 | 32 / 8 / 1 / 14 | 9433 | 538 | 33.337562 |
| 0.5 | 48/55 (87.3%) | 13 | 42 | 35 / 5 / 7 / 8 | 5563 | 310 | 19.339458 |
| 0.6 | 46/55 (83.6%) | 10 | 45 | 36 / 4 / 9 / 6 | 4275 | 240 | 15.011657 |
| 0.7 | 40/55 (72.7%) | 0 | 55 | 40 / 0 / 15 / 0 | 0 | 0 | 0.000000 |
| 0.8 | 40/55 (72.7%) | 0 | 55 | 40 / 0 / 15 / 0 | 0 | 0 | 0.000000 |
| 0.9 | 40/55 (72.7%) | 0 | 55 | 40 / 0 / 15 / 0 | 0 | 0 | 0.000000 |
| 1.0 | 40/55 (72.7%) | 0 | 55 | 40 / 0 / 15 / 0 | 0 | 0 | 0.000000 |

## Reading boundary

Thresholds 0.0 through 0.3 all have 55/55 assigned success while tool-call count falls from 55 to 25. Threshold 0.4 has 54/55 success with 22 tool calls, and the frozen 0.5 decision has 48/55 with 13 tool calls. These are descriptive points, not a post-hoc threshold selection.

The token and seconds columns sum already-observed shared-action generation fields for rows routed to TOOL. They are counterfactual proxies, not measured end-to-end policy latency or dollar cost. All shared actions in this bounded three-tool pilot executed correctly, so this curve must not be generalized beyond this development slice.
