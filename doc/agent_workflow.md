# XSlim 2.2.0 development workflow

[中文](agent_workflow_zh.md) · [Install an agent plugin](../plugins/README.md) · [Samples](../samples/v2/)

The agent chooses experiments and allocates the budget. XSlim resolves policies, transforms models, measures results and replays frozen decisions. Check `xslim capabilities --json` first. Configurations without `schema_version` and `precision_policy` retain the legacy dispatch path.

## First session in Agent Mode

Run the installer in the XSlim 2.2.0 source root containing `plugins/`. Point `PROJECT` at an existing model project. Choose `codex`, `dsh`, `claude` or `all` for `--host`. The [plugin guide](../plugins/README.md) covers skill discovery.

```bash
PROJECT=../my-model
python -m pip install .
xslim capabilities --json
python plugins/install.py --host codex --project "$PROJECT"
```

Check `result.version`, `config_versions` and `workspace_commands`. Open a new session in the model project with the same Python environment. Start with a read-only request.

> Use xslim-tune to inspect model.onnx and the preprocessing and evaluation code. List the input and output names, types, dynamic dimensions, eligible precision routes and any missing evaluation data. Stop before conversion.

### Define the goal and prepare inputs

Keep the original floating-point ONNX model and its external weights. V2 requires a model that fits in memory and serializes to less than 2 GB. The agent can draft the goal and policies. Provide actual paths, preprocessing, deployment settings and constraints that must stay fixed.

| File | Purpose | What to check |
|---|---|---|
| `goal.json` | Acceptance criteria for a run, `schema_version: 1` | Allowed `routes`, metric and units, performance limits, device, input shapes and budget |
| `float.json`, `static.json` or `dynamic.json` | Policy for one conversion, `schema_version: 2` | One `precision_policy.int8_mode` per candidate, default precision, fallback order and locked groups |
| `data/calibration.txt` | Calibration samples for static INT8 regions | Reference the same list in the goal and policy. Float and dynamic routes need no static calibration |
| `data/tuning.txt` | Real inputs for comparing candidates | Keep samples, preprocessing, shapes and threads consistent |
| `data/validation.txt` | Independent inputs reserved for final acceptance | Split by original sample. Re-encoding, cropping or rebatching can hide a shared source |

Each line names one file relative to the list. Use NPY for a single input and NPZ keyed by model input names for multiple inputs. Preserve full shapes and types. Check `inputs` and `outputs` from `inspect` before adapting sample names or resolving dynamic dimensions.

Prefer labeled task evaluation. Built-in evaluators cover classification Top-1 and detection under the [documented output contract](evaluator_v2.md). For other tasks, check your evaluator and validate any proposed metric before treating it as evidence. With no labels, you can specify cosine, NMSE and near-zero tolerances for each floating output against FP32. Non-floating outputs must match exactly. Even if numerical checks pass, mark **task accuracy unverified**. A mandatory task criterion remains pending without task evidence.

### Give the agent a goal

Replace the brackets below or use the [interactive guide](../docs/index.html). Let the agent explore within budget while keeping the tolerances, target, splits and locks fixed.

> Use xslim-tune to optimize model.onnx with the preprocessing and separate lists in data/. Target [device, backend and threads]. Relative to FP32, require [task metric and tolerance] with P95 latency at most [limit] ms. Minimize P50 latency within [time budget]. Keep a floating-point control and evaluate eligible INT8 routes separately. Freeze the selection before using the independent validation set. Report trade-offs, missing evidence and unmet constraints. Export a passing model with replay files.

Use the following commands to check the agent's work or run the workflow manually. If an agent already created `run`, start with `status`. Direct conversion and workspace execution are separate entry points.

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

## Read a workspace

- `status` and `compare` return the current snapshot. Look up `result.current` in `result.candidates`. A newly planned candidate only appears there after conversion. Read its `evaluation` and `performance` records. Leave missing measurements out of rankings.
- Compare `used` with the goal budgets. Local trials, full conversions and device trials count separately. Ask the agent to continue in the existing workspace. The `resume` command checks state and recovers interrupted publication. The agent or caller still chooses the next experiment.
- Check `rules`, `locked`, `precision` and `fallback_from` in the plan's `nodes`. A `coverage.status` of `no_int8_target` means the result fell back to floating point. Planned precision alone cannot establish which kernels ran on the target.

## Target execution and delivery

Run on the machine with the actual SpacemiT EP library, data and source. The device alias is descriptive. The runner is local. Preserve path bindings if moving a workspace. Set `SPACEMIT_EP_LIB` to the EP library path on the target.

```bash
xslim evaluate --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim benchmark --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
```

Compare the evaluation and benchmark results. Finalize only when the current candidate is your selection.

```bash
xslim finalize --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
```

Export after `finalize` returns `delivered`. Replay and verification can run independently later.

```bash
xslim export --workspace run -o delivery --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
xslim verify --manifest delivery/manifest.json -i model.onnx --goal goal.json --ep-lib "$SPACEMIT_EP_LIB" --json
```

Evaluation, measurement and finalization accept `--candidate` with an existing candidate digest or default to the current candidate. CPU results are diagnostic. Finalization seals the choice, independently reconstructs the graph from the original and frozen tensor changes, verifies its digest, then evaluates held-out inputs and measures performance. Numerical acceptance without labels leaves task quality unverified. Missing device or required kernel evidence leaves delivery pending. The holdout cannot be used for reselection.

Only accepted candidates can be exported. A delivery contains the model, frozen data, manifest, plan, precision report, verification and summary. Replay also works offline with a candidate manifest. `config.resolved.json` summarizes the decisions. Replay requires the original, manifest and frozen files, independently of the agent and knowledge base. Verify requires the accepted delivery and the same contract and data identity.

The CLI returns `schema_version`, `state`, `result` and `errors`. Codes 2, 3, 4 and 5 respectively signal invalid requests, pending evidence, infeasibility and execution failure. Read `passed`, `device_verified` and individual evidence fields for diagnostic and measurement operations. Only `delivered` indicates full acceptance.

### What to keep

| Files | Purpose |
|---|---|
| `model.onnx`, `report.md` | Deployable model and human-readable acceptance summary |
| `manifest.json`, `frozen.pb` | Digests of the source, output and files, plus the graph layout and tensor changes needed to rebuild |
| `precision_plan.json`, `precision_report.json`, `config.resolved.json` | Compare the plan with the exported regions and inspect the effective settings. Replay verifies these files against the manifest |
| `verify.json` | Acceptance state, target, quality, performance and binding to the goal and data |

Keep the original model and external weights separately. Use `replay` to rebuild into a new path. To recheck quality and latency, supply the original goal, matching data and target runtime to `verify`.

### Troubleshoot a run

| Symptom | Next check |
|---|---|
| Missing skill or CLI | Run `xslim capabilities --json` inside the host. Check the project root, PATH and [host configuration](../plugins/README.md) |
| `UNMATCHED_RULE` or `STALE_PLAN` | Inspect source node names and IDs again. Use the latest plan digest for a patch |
| `EVIDENCE_MISMATCH` | Check the original model, manifest and data. Restore the bound files or start a separate run for the new conditions |
| `pending` | Read `result.missing_evidence` or `errors`. Supply missing inputs, device or runtime library. The current workflow cannot automatically supply mandatory kernel precision evidence |
| `infeasible` | Check `accuracy.passed`, `performance.passed` and failed outputs. Keep the result and use an independent holdout for any later selection |
| `BUDGET_EXHAUSTED` or `failed` | Check the budgets, `errors` and `stop_reason`. Preserve consumed trials and failure records when resuming |
