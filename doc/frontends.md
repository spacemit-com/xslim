# XSlim 3.0 frontends and migration

[简体中文](frontends_zh.md)

| Source | Python API | Workflows |
|---|---|---|
| Floating ONNX file or ModelProto | `xslim.onnx` | Inspection, planning, PTQ, mixed precision, deployment checks and Agent search |
| PyTorch module and example inputs | `xslim.torch` | Native TorchAO PT2E PTQ and QAT, frozen scales or LSQ, ONNX export |

Agent uses the same ONNX planning and conversion code. Run `validate` on a quantized TorchAO export. Start a new plan from a floating model. ONNX IDs depend on the model fingerprint, so replan after any change to the source.

## Plan before conversion

```python
from xslim import onnx as xs

plan = xs.plan("model.onnx", preset="dynamic_int8")
print(plan["coverage"])
model = xs.quantize("model.onnx", output_path="q.onnx", preset="dynamic_int8")
print(xs.validate("q.onnx", ["input.npy"])["inference"])
```

```bash
xslim inspect -i model.onnx --json
xslim plan -i model.onnx --preset dynamic_token --json
xslim quantize -i model.onnx --preset dynamic_token -o token.onnx --json
xslim validate -i token.onnx --sample input.npy --json
xslim analyze -i model.onnx -q token.onnx --report token.report.json --sample input.npy -o layers.md --json
```

Choose either `-c policy.json` or `--preset`. In Python call `xs.quantize(source, config, output_path)` with a file or dictionary as the configuration. Inspect `.plan.json` for selections and fallback reasons and `.report.json` for actual graph changes. Whole-model backends decide coverage at conversion time. Their plan says `backend_decides` and the report counts emitted operators. Check `xslim capabilities --json` for supported operators and modes in your installation.

| `precision_policy.preset` | Behavior |
|---|---|
| `static_int8` | Static INT8 on eligible regions. Supply calibration inputs in a configuration |
| `static_balanced` | By default skip Add, Mul, Sub and Sigmoid without constant inputs |
| `static_conservative` | By default select only Conv, ConvTranspose, Gemm and MatMul |
| `dynamic_int8`, `dynamic_token` | Per-tensor or per-token dynamic activations for MatMul and Gemm with constant matrices |
| `weight_only_int8` | INT8 weight storage with DQ and floating computation |
| `fp16`, `fp32` | Convert eligible floating ports or keep a floating baseline |
| `optimize` | Separate standard simplification pass. Remove internal Identity and lift tensor Constants into initializers |

Quantization presets fall back to FP32 by default. Rules take precedence and unsupported explicit choices fail. Choose either `preset` or `default`. Match a path by tensor names with `match.tensor_range`, for example `{"from":["image"],"to":["features"]}`. See [configuration](configuration.md#v3) for profile fields, granularity and opsets.

See [static.json](../samples/v3/static.json) for a calibration example. Provide real samples for every input. Set `calibration_parameters.broadcast_single=true` to repeat an input that has just one sample. When standalone conversion selects static regions, `analysis_enable=true` produces `.analysis.md` and JSON metrics using at most 16 calibration batches. For separate diagnostics call `xs.analyze` or `xslim analyze` with preprocessed NPY, named NPZ or, in the CLI, `--data-list`. Layer analysis replays deterministic inference in groups on CPU and lists omissions. Measure accuracy and speed on the uninstrumented artifact. Reserve a separate validation set.

## Migrate an existing project

```bash
xslim migrate -c old.json -o compatible.json
xslim migrate -c old.json --mode upgrade -o expanded.json
xslim migrate --goal goal-v1.json --policy policy-v2.json -o goal-v2.json
xslim plan -c compatible.json -i model.onnx --json
```

- File input defaults to `<stem>.q.onnx`. An explicit `output_prefix` produces `<prefix>.onnx`. An in-memory model alone defaults to `model.q.onnx` in the working directory. Pass an explicit output path to fix the filename. Conversion rejects overwriting the source or external weights.
- `xs.migrate(config)` returns a new configuration. Unversioned files resolve paths from the working directory. Versioned files resolve paths from their own directory. Migration writes absolute paths. Adjust them when moving between machines. `xslim.quantize_onnx_model(config, source, output)` keeps its argument order. Reading v2 directly preserves the v2 plan and workspace formats.
- Compatible migration maps global levels 0, 1 and 2 to whole-model `ppq` with custom settings, truncation, reassembly and original dispatch. Level 3 uses `ort`, which may emit Microsoft QAttention and DynamicQuantizeLSTM. Level 4 uses `float16` and 100 uses `optimizer`. These backends accept one matching whole-model preset without local v3 rules. `skip_onnxsim=true` skips pre-quantization simplification.
- Compatible v2 migration translates `int8` to named profiles and keeps `operator_set=v2` and `domain_policy=preserve`. For example, a Gemm that previously fell back to FP16 keeps that choice. `--mode upgrade` enables broader operator coverage. Remeasure accuracy and latency. Local level 3 upgrades to floating preservation. Keep the compatibility backend for truncation or local level 2. Scope presets do not guarantee numerical parity with whole-model PPQ.
- `xs.migrate_goal(goal, policy=...)` converts goal 1 to goal 2, granting only profiles corresponding to the supplied v2 policy and disabling mixing. Omit policy to translate default profiles from the authorized routes. Use a new workspace path. Existing workspaces, budgets already spent, patches and acceptance evidence stay separate.

## Deployment boundaries

- Standard ONNX is the default. `model_parameters.domain_policy=preserve` keeps existing custom domains and functions. Nested graphs allow unchanged pass-through only. Training graphs, sparse initializers and quantized sources are outside regional quantization. To request specialized fusions, run `xslim optimize -i model.onnx -o fused.onnx --domain-policy spacemit` separately and check the resulting graph and runtime dependencies.
- `xslim repack -i q.onnx -o packed.onnx --external-data external` changes storage. The default is `auto`. Small models also allow `inline`. For external models at or above 2,000,000,000 expanded bytes, use file paths, keep the source opset and select only dynamic INT8, W8 or floating pass-through. The return value is a header with relative references. Deploy it alongside its data file. Choose a new name if the data file already exists. Agent workspaces, layer analysis and regional static quantization still need small in-memory graphs.
- `static_ppq` uses PPQ. `integer_domain` allows integer data to pass through. `activation_qdq` adds activation QDQ around floating operators. Actual fusions, kernel precision and latency depend on the execution provider. Use `--ep-lib libonnxruntime_ep_spacemit.so --cpu-fallback forbid --sample input.npy` to check complete assignment. Per-token graphs may require CPU fallback. On x86-64 without VNNI, compare U8×S8 results with `--x64-quant-precision` or `target.x64_quant_precision=true`. Check reported session settings and retest shared weights.
- Per-tensor activation quantization uses standard DynamicQuantizeLinear. When the span of signed extremes exceeds FP32, set `"activation":{"granularity":"per_tensor","safe_range":true}` in the dynamic profile. This halves the input and restores its scale to reduce range overflow. Extra operations can affect fusion. A shared scale can still lose resolution and products or outputs can still overflow.

## Native TorchAO

```python
from xslim.torch import XSlimQuantizer, prepare, convert, export_onnx

q = XSlimQuantizer(is_qat=False)
prepared = prepare(model.eval(), (example,), quantizer=q)
for x in calibration:
    prepared(x)
converted = convert(prepared)
export_onnx(converted, (example,), "torch.onnx")
```

Reload the model before each trial. `convert` requires valid observations. Export inherits the captured dynamic shape constraints. See [TorchAO](examples.md#torchao) for W8A8, W4A8, W4A4, PTQ-initialized QAT, frozen scales and LSQ.
