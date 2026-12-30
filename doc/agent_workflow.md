# XSlim 3.0 Agent workflow

[中文](agent_workflow_zh.md) · [Install an agent plugin](../plugins/README.md) · [Samples](../samples/v2/)

The agent chooses experiments and allocates the budget. XSlim resolves policies, transforms models, measures results and replays frozen decisions. Check `xslim capabilities --json` first. Configurations without `schema_version` and `precision_policy` retain the legacy dispatch path.

## First session in Agent Mode

Run the installer in the XSlim 3.0 source root containing `plugins/`. Point `PROJECT` at an existing model project. Choose `codex`, `dsh`, `claude` or `all` for `--host`. The [plugin guide](../plugins/README.md) covers skill discovery.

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

Replace the brackets below before sending the request. Let the agent explore within budget while keeping the tolerances, target, splits and locks fixed.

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

<a id="v3"></a>
## Policy 3 workspaces

Copy [mixed.json](../samples/v3/mixed.json) and [goal.json](../samples/v3/goal.json) next to your float model. Adapt the sample lists, labels, input names, shapes, device and budgets. Goal 2 declares the exact named profiles authorized for a policy 3 run. Set `allow_mixed` to true to combine multiple INT8 modes. Goal 1 still selects independent v2 routes. Keep patch 1 for v2 and patch 2 for v3. The JSON response envelope stays at version 1.

```bash
xslim prepare --goal goal.json --json
xslim plan --workspace run -c mixed.json --json
xslim quantize --workspace run --json
xslim analyze --workspace run --mode profiles --profiles compact,fp32 --max-trials 4 --json
```

Add `--groups` with comma-separated group IDs from the plan to restrict the search. Each trial changes one unlocked group and measures tuning inputs. The parent remains current. Save a returned trial's `patch` object to a file and run `xslim plan --workspace run --patch patch.json --json`, then quantize. A patch must include the current `base_plan_digest`, `schema_version: 2` and `overrides` with `group_id` and `use`. The planner checks allowed profiles, data and region dependencies again. `recipe apply --policy-version 3` translates a compatible single-route recipe. Mixed and weight-only results are excluded from the historical single-route knowledge store.

The candidate manifest binds the build environment. A changed build requires a new workspace. Static region reuse requires matching profiles, fragment, calibration settings and actual ordered boundary tensors, including progressive predecessors. Replay reads the sealed deltas without calibration. The goal's `target.optimization_level` accepts `disabled`, `basic`, `extended` or `all` (default). For each shape, review provider events and CPU fallbacks. Every requested EP shape needs actual EP execution. `cpu_fallback: forbid` rejects CPU work. Kernel precision stays unverified without independent tracing.

Pin `target.architecture` (for example `riscv64`), `target.ep_sha256` and `target.ort_version` when a specific deployment is required. A different EP build or host then fails preflight before validation. A descriptive `device_ref` alone cannot establish machine identity.

To compare activation granularity in 3.0, declare both `whole` and `rows` from the [dynamic example](examples.md#dynamic-token) in the goal and policy. Use `analyze --workspace run --mode profiles --profiles whole,rows` with the desired `--groups`. These profiles share one dynamic INT8 mode. A per-tensor authorization does not grant per-token access. Both granularity and selected profile participate in caching. Use the workspace's actual fallback evidence when ranking for a target.

### Migrate a project

[Migrate](frontends.md) the policy and goal separately. Create a fresh workspace and repeat planning and acceptance. Profile trials retain failed measurements and reasons. Ranking excludes failed candidates and incomparable NMSE for zero references. Workspaces store single-file models that fit in memory.

<a id="autoquant"></a>
## AutoQuant mixed-precision search

Copy the [example goal](../samples/v3/autoquant.json) next to your model and adjust paths and limits. Use one path per line, relative to the list file. Classification labels are a JSON object mapping sample filenames to integer classes. Use separate tuning and validation sets. `max_drop=0.005` allows a drop of 0.5 percentage points in Top-1.

```bash
xslim autotune --goal autoquant.json --profiles whole,rows,compact,fp32 --max-trials 8 --json
xslim autotune --workspace autoquant-run --profiles whole,rows,compact,fp32 --max-trials 12 --json
```

The first command creates a workspace. The second resumes the same search up to a cumulative 12 trials including the seed, failures and completed trials. XSlim replays feedback in order and checks candidate artifacts. Changing the search scope, size cap, backend or build environment separates earlier measurements from the new ranking. Budgets are shared across searches. Sealed workspaces cannot resume tuning.

A fresh workspace starts from FP32 by default. Use `-c policy.json` for a v3 seed or use the current plan in an existing workspace. The search compares global alternatives, bisects editable groups in topological order, accumulates changes using measured feedback and refines individual groups. It can try combinations of compressed profiles even if the floating control is fastest. Locks, allowed lists and goal permissions always apply. `allow_mixed=false` permits different granularities of dynamic INT8 together but prevents combining static, dynamic and weight-only algorithms. The heuristic can only recommend candidates it has tried.

In `autotune.json`, `trials` lists seed-relative overrides, precision counts, bytes, measurements or failure reasons. The engine screens size and tuning accuracy before benchmarking each shape. Failed, late and incomparable NMSE trials are excluded. `pareto` contains candidates that are nondominated on accuracy, P50 and model bytes. `best_accuracy` and `best_latency` prioritize accuracy and speed respectively. `best_balanced` minimizes the largest distance from the best value on each dimension after normalizing by that dimension's range on the frontier. By default `selected` uses `best_latency`. The optional latency band changes the final choice as described below. These fields are candidate IDs. Find each model under `candidates/<ID>/model.onnx`. Different objectives may select the same model.

Without `--ep-lib` the search uses CPU measurements for screening. `searched` means a feasible candidate was found. `infeasible` means none of the evaluated options met the constraints. Check `stop_reason`, `used` and failure records. Time is checked between stages. A conversion or measurement may overrun, in which case the late trial cannot win.

On the target device, the following command searches, seals one winner, verifies it and exports a delivery. Use a fresh workspace for a new experiment and pin target identity. The example forbids CPU fallback, so candidates requiring it cannot qualify.

```bash
xslim autotune --goal autoquant.json --ep-lib ./libonnxruntime_ep_spacemit.so --finalize -o delivery --json
```

For separate steps, search with `--ep-lib` then run `xslim finalize --workspace autoquant-run --candidate <selected> --ep-lib ...`. **The current plan stays on the seed. Pass the selected ID explicitly.** Only finalization scores the holdout. Preparation and resume read the data for fingerprint and overlap checks. A failed acceptance never promotes the next candidate on the same holdout. Only `delivered` allows export.

<a id="domain-search"></a>
## Search activation domains

With `--search-domains` AutoQuant tests the seed settings first for each precision proposal, then toggles one, two and three of the requested decisions, in `relu`, `relu6`, `residual` order. The maximum is eight combinations per precision proposal. Only unlocked static operators of the corresponding type create axes. An initial FP32 control has no eligible axes until a precision edit selects static INT8. The best measured result for the proposal guides subsequent precision edits. The default trial budget can stop this process early.

Each converted combination uses the normal conversion budget. Identical ONNX bytes within this search are recorded as `identical_model` with `duplicate_of`. They consume no additional evaluation trial and cannot earn another position by timing noise. `domains` in each trial gives enabled options, `domain_counts` gives actual rewrite counts. `selected_domains` is the winning configuration, `[]` for all off, or `null` without a winner. Read `selected` and `plan` for the precise candidate and resolved configuration. Use the same domain search scope when resuming. Changing that scope starts a separate ranking, retaining workspace budgets.

<a id="adaptive"></a>
## Choose between close candidates

First screen candidates under the normal precision, size, accuracy, provider and per-shape latency constraints. Setting `--latency-tolerance 0.01` admits every feasible, distinct model with P50 at most 1.01 times the fastest feasible P50. The band is anchored to the minimum. A chain of small differences cannot widen it. Choose the lowest accuracy loss inside the band. Break ties by fewer precision overrides plus realized domain rewrites, then lower P50, fewer bytes and candidate ID. This preference applies to the final selection. The proposal heuristic still uses measured screening latency.

For `classification.top1`, `--initial-samples 64` starts with the first 64 files of `inputs.tuning`. Put one preprocessed sample per file in a fixed representative order. Include every input shape in that prefix. The rest of this list is a reserve, separate from calibration and validation. Duplicate tensors are rejected. All timing uses the initial prefix, even when accuracy evaluation expands.

If two or more candidates remain and the lead is small, double the common prefix up to the full list. Run only the newly added files for each finalist. Recompute Top-1 and the drop from the same FP32 reference on each cumulative set. Stop if nobody passes, the leader separates, the pool is exhausted or the budget cannot cover a full round. Only complete rounds count toward selection. Each additional candidate evaluation costs one local or device trial, with one device trial reserved for acceptance. A retry reuses completed segments with matching identities. Changing the initial prefix starts a separate screening history. Changing only the latency margin can reuse screening evidence.

`trials`, `best_latency`, `best_accuracy`, `best_balanced` and `pareto` describe the common initial comparison. `selection` records the shortlist, cutoff in milliseconds, rewrite counts, rounds, stopping reason and finalist scores. `selected`, `selected_domains`, model and manifest paths identify the actual winner. Only explicit finalization scores the independent holdout. A late or incomplete round never substitutes for acceptance.
