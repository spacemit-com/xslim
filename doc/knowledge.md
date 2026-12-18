# Quantization recipes and local evidence

[中文](knowledge_zh.md)

A Recipe is a declarative starting point. A model profile maps structural roles to original node IDs. Each change remains an experiment, and a recommendation cannot override user locks, accuracy limits or a target capability.

## Inspect and expand

```bash
xslim recipe list --json
xslim recipe inspect patterns/se-gate --json
xslim recipe match -i model.onnx --route static --capabilities fp16,local_replay --json
xslim recipe apply -i model.onnx --route static --recipe base/static --recipe patterns/se-gate --capabilities fp16,local_replay --json
xslim recipe validate --recipe-file draft.json --json
xslim knowledge search --query matmul --lang en --json
```

Instead of `-i`, supply `--profile profile.json` or `--workspace run` containing `model_profile.json`. Matching returns `matched`, `excluded` or `uncertain`, a digest, missing capabilities and role bindings. Obtain the capability list from the active engine and target. An unknown requirement must be checked before applying. The bundled `base/static`, `base/dynamic`, `base/none` and `patterns/se-gate` are drafts with no claimed model results.

`recipe apply` returns a fresh schema-2 configuration fragment in `result`. Add model and calibration data as appropriate and submit the merged configuration to `plan`. Review user constraints before accepting new rules. A standalone structural recipe leaves unmatched floating compute at FP32. At most one base can be composed with pattern and model rules. Model-specific rules outrank pattern suggestions. Contradictory proposals within one tier require separate trials. Save the concrete plan and recipe digest for reproduction. Experiments in `tuning` describe available tests, with no embedded programs.

## Record a measured pair

Trial identity includes the execution environment. CPU and device measurements of the same candidate remain separate. Conflicting results under the same environment and trial require rechecking.

Use `KnowledgeStore.record(event)` or `xslim knowledge extract --event event.json --json` after an attributable precision change. Use one event per metric with the following fields.

| Field | Contract |
|---|---|
| `run_id`, `trial_id`, `model_fingerprint` | Stable run/trial identifiers and the actual model SHA-256 hex digest |
| `route`, `pattern`, `role` | `static`, `dynamic` or `none` and a recognized structural role, e.g. `squeeze_excitation` / `gate` |
| `previous`, `use` | Two different precisions from `int8`, `fp16` and `fp32` within the route |
| `metric`, `metric_name` | `task`, `numeric`, `operator`, `block`, `latency` or `memory` and the exact metric name |
| `direction`, `tolerance` | `maximize` or `minimize` and a non-negative tie tolerance in the metric's units, default 0 |
| `environment` | Identity of the actual hardware, runtime, versions and settings |
| `baseline`, `candidate` | Objects with finite `value`, positive integer `sample_count` and matching `protocol_id` based on sample identity, processing, metric and measurement protocol |
| `status` | `ok` for a measured pair. `pending`, `timeout`, `offline`, `invalid` or `failed` contributes no vote |

The caller verifies data identity, actual target execution and attribution. The store can check declared metadata but cannot attest its provenance. Do not report validation data as tuning evidence. Do not convert output agreement into a business accuracy claim.

## Reuse, rollback and export

```bash
xslim knowledge search --route static --metric numeric --metric-name nmse --environment "$ENV_ID" --profile profile.json --capabilities fp16 --json
xslim knowledge candidates --json
xslim knowledge show --id "$ENTRY" --history --json
xslim knowledge rollback --id "$ENTRY" --revision "$PREVIOUS" --expected-revision "$CURRENT" --json
xslim knowledge export --id "$ENTRY" --output contribution --json
xslim knowledge validate --json
```

A repeated measurement does not increase the independent model count. Positive evidence for one model is `observed`. More than one distinct model with positive evidence and no counterexample yields `recommended` locally. Reusing one trial ID for conflicting measured results quarantines the observations. Counterexamples or conflicts set `recheck`. Invalid or tied evidence alone stays `candidate`. Revision rollback creates a new branch of the local history, retaining the original facts. Check the evidence class and matching conditions before trying any recommendation.

Storage defaults to `$XDG_DATA_HOME/xslim/knowledge` or `~/.local/share/xslim/knowledge`. `XSLIM_KNOWLEDGE_HOME` overrides it. The more restrictive of `--mode` and `XSLIM_KNOWLEDGE_MODE` wins. `shared_local` stores local keyed identities, structural terms and counts. `project --project PATH` separates the database by project root and blocks export. `isolated` skips persistent learning and ignores local recommendations. The built-in resources can still be inspected explicitly.

Export writes draft materials to a new local directory. It omits client text, weights, sample files, raw measurements, machine identities and model hashes. It performs no upload. Keep raw evidence in the project. Verify and review each shared contribution independently, with authorized sources and a reproducible counterexample. The offline resource check cannot verify a claim or approve publication.

When preparing a workspace, the engine looks up local drafts for the permitted routes, structure and CPU tuning environment. Comparable parent and child evaluations can automatically record a single structural role change.

## Generate an INT8 candidate by convolution weight size

The `base/conv-budget` recipe is a draft. Use a fresh profile with Conv weight counts.

```bash
xslim inspect -i model.onnx -o profile.json --json
xslim recipe match --profile profile.json --route static --capabilities fp16 --json
xslim recipe apply --profile profile.json --recipe base/conv-budget --conv-weight-fraction 0.35 --capabilities fp16 --json
xslim knowledge search --query conv-budget --json
```

Rank standard Conv nodes by immutable floating initializer element count, breaking ties by graph order. Take the shortest prefix reaching a fraction in (0,1], default 0.35. Each consumer counts separately for shared weights. This measures eligible Conv weight volume. It cannot predict total parameters, compute or device performance. Structural rules can override the base proposal. Inspect the effective `plan.coverage` and actual graph.

Supply model and real calibration settings to the returned `result` fragment. Compare FP32, FP16 and a generic static control. If the budget permits, try fractions such as 0.15, 0.35, 0.55 and 0.75. For sensitive classifier projections, restore individual groups from a common parent. Screen on tuning inputs, freeze the chosen plan and check it on independent data.
