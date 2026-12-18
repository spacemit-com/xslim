# XSlim 2.2.0 development workflow

[中文](agent_workflow_zh.md) · [Install an agent plugin](../plugins/README.md) · [Samples](../samples/v2/)

The agent chooses experiments and allocates the budget. XSlim resolves policies, transforms models, measures results and replays frozen decisions. Check `xslim capabilities --json` first. Configurations without `schema_version` and `precision_policy` retain the legacy dispatch path.

## Direct conversion

Use the `float.json` sample alongside a floating `model.onnx`. Public I/O stays intact.

```bash
xslim inspect -i model.onnx -o profile.json --json
xslim plan -c float.json --json
xslim quantize -c float.json -o candidate.onnx --json
```

```python
import xslim

profile = xslim.inspect_model("model.onnx")
plan = xslim.plan_model("model.onnx", "float.json")
model = xslim.quantize_onnx_model("float.json", output_path="candidate.onnx")
```

`plan` checks conversion capabilities and resolves rules against the source graph. `quantize` works on a copy and writes the model, `candidate.plan.json` and `candidate.report.json`. The Python conversion API still returns a ModelProto. Use a new output location. Graph checks cover the export contract. Runtime precision requires separate evidence.

## Persistent workspaces

Both `--workspace run` and `--workspace=run` select workspace execution. A local search charges every distinct trial when it starts, including the baseline and interrupted evaluations. Cache hits do not consume a trial.

Adapt the [numerical goal](../samples/v2/goal-numeric.json), [classification goal](../samples/v2/goal-task.json) or [COCO detection goal](../samples/v2/goal-coco.json) as `goal.json`. Set the actual device, names, shapes, thresholds and budget before experimentation. Supply the source and your own data. The tuning, validation and optional calibration entries under `inputs` refer to file lists. Paths inside each list resolve relative to the list itself. Keep the original dimensions and dtype of preprocessed inputs. Reserve an independent validation set. See the [evaluation contract](evaluator_v2.md).

```bash
xslim prepare --goal goal.json --json
xslim plan --workspace run -c float.json --json
xslim quantize --workspace run --json
xslim evaluate --workspace run --json
xslim status --workspace run --json
xslim resume --workspace run --json
xslim compare --workspace run --json
```

Prepare requires a new directory. Writers take a lock. Status and compare read an atomic snapshot. The current plan digest identifies the selected request. Replan when the source or policy changes. Quantization checks the integrity of cached candidates. Failed attempts count once started. Reserve one full conversion and one board trial for final acceptance. Wall time includes pauses. Workspace state is local to this engine version.

For a local change run `xslim plan --workspace run --patch patch.json --json`. Supply `schema_version: 1`, the current `base_plan_digest` and a list of `overrides` with `group_id` and `use`. Stale plans, locks and disallowed edits fail. The initial implementation assigns group IDs to individual source nodes. Static regions can contain several groups.

```bash
xslim analyze --workspace run --mode sensitivity --restore fp32 --max-trials 3 --json
xslim search-local --workspace run --request search.json --json
```

Sensitivity restores groups independently from the same parent. Use `--groups` with comma-separated IDs for a subset. Inspect failures as well as ranked gains. This consumes local trials and full conversions while retaining the original parent. [Local search](calibration_v2.md) can run on captured region inputs. Prefer that for initial screening. Caching covers complete candidates and boundaries inside a conversion. General cross-trial suffix execution is deferred. The workspace checks direct input overlap. Separate derived or rebatched data by provenance as well.

The `recommendations` field of `prepare` returns local drafts by allowed route for the matching structure and CPU tuning context. Recommendations leave the plan and user locks untouched. Comparable tuning measurements for a single structural role change can produce a scoped observation. The goal's `knowledge.mode` accepts `shared_local`, `project` and `isolated`. The environment can narrow the scope further. See [local knowledge](knowledge.md).

## Target execution and delivery

Run on the machine with the actual SpacemiT EP library, data and source. The device alias is descriptive. The runner is local. Preserve path bindings if moving a workspace.

```bash
xslim evaluate --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim benchmark --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim finalize --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim export --workspace run -o delivery --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
xslim verify --manifest delivery/manifest.json -i model.onnx --goal goal.json --ep-lib "$SPACEMIT_EP_LIB" --json
```

Evaluation, measurement and finalization accept `--candidate` with an existing candidate digest or default to the current candidate. CPU results are diagnostic. Finalization seals the choice, independently reconstructs the graph from the original and frozen tensor changes, verifies its digest, then evaluates held-out inputs and measures performance. Numerical acceptance without labels leaves task quality unverified. Missing device or required kernel evidence leaves delivery pending. The holdout cannot be used for reselection.

Only accepted candidates can be exported. A delivery contains the model, frozen data, manifest, plan, precision report, verification and summary. Replay also works offline with a candidate manifest. `config.resolved.json` summarizes the decisions. Replay requires the original, manifest and frozen files, independently of the agent and knowledge base. Verify requires the accepted delivery and the same contract and data identity.

The CLI returns `schema_version`, `state`, `result` and `errors`. Codes 2, 3, 4 and 5 respectively signal invalid requests, pending evidence, infeasibility and execution failure. Read `passed`, `device_verified` and individual evidence fields for diagnostic and measurement operations. Only `delivered` indicates full acceptance.
