# Static regions in precision policies v2

[简体中文](static_region_zh.md)

With `precision_policy.int8_mode` set to `static`, XSlim sends only the selected static regions to
PPQ. The remaining nodes may use FP16 or FP32. For a residual such as
`A → B → D` with a skip `A → D`, a floating B keeps static A and D in separate regions. D receives
both A and B outputs from the original floating graph for calibration.

## Data

Provide one `calibration_parameters.input_parameters` entry with a real `data_list_path` per
model input. Name each input explicitly when the configuration order differs from the model.
Use the same number of rows and the same row order for all lists. Paths inside a list are relative
to that list. NPY values must match the model dtype. They may include their batch dimension,
or provide one sample per file without the batch dimension. Image and raw input use the existing
preprocessing settings. Raw input needs concrete non-batch dimensions.

To share one workspace calibration list, set `file_type` to `npz` on every input and use the
same `data_list_path` as `inputs.calibration`. Each archive must contain one preprocessed tensor
per model input with matching name, dtype and full rank. Omit `preprocess_file`.

`calibration_step` limits the number of batches. Empty lists, nonfinite inputs and incomplete
final batches are invalid. For multiple regions, XSlim collects the requested intermediate inputs
in one CPU ONNX Runtime pass per batch with graph optimization disabled. Only the required
boundaries are spooled to a temporary file during conversion. Allow enough temporary space
for their full-precision values. The report lists the actual number of batches.

## Supported profiles

Static operators cannot freeze an initializer that is also a graph input. An unsupported default
follows the configured fallback order. Explicit unsupported rules fail during planning.
A runtime bias stays FP32. INT32 bias requires an immutable initializer.

- Static data boundaries use FP32. Supported standard-domain operators are Conv, ConvTranspose,
  Gemm, MatMul with constant weights, Add, Sub, Mul and Relu. ConvTranspose uses uniform
  padding (default zero) without explicit output shape or auto padding.
- Weights support symmetric signed INT8 with per-tensor or per-channel scales. Grouped
  ConvTranspose requires per-tensor weights. Bias defaults to FP32. Requested INT32 bias
  must be representable and backed by a constant.
- Activations use per-tensor signed or unsigned INT8. Unsigned activations must be asymmetric.
  Automatic calibration inside a profile supports `selection: "tensor"`. Run `search-local`
  with separate tuning samples for operator or block selection and specify the chosen method
  in the conversion profile. Conflicting settings for a shared activation domain are rejected.

## Report and verification

Each region records source node indices, ordered inputs and outputs, effective quantization
parameters, and per-domain selections when applicable. A `reused_tensor` entry identifies an
equivalent upstream activation that replaced a redundant pair of QuantizeLinear and DequantizeLinear.
Shared source weights are isolated per region. If an intermediate also leaves a region, XSlim
prevents local activation fusion and equalization from silently changing that observable port.

These checks cover the exported ONNX graph. Measure task quality and target execution separately.

## Calibration source

`calibration_parameters.source` defaults to `reference`. It taps several boundaries in the floating source together for screening. With `progressive` the engine converts regions in dependency order. Each subsequent region observes the realized upstream graph, including FP16 islands. This can repeat prefix inference. Check `calibration_source` in the report and compare both candidates on the same tuning inputs.

## V3 extensions

[Static presets](frontends.md) add 12 integer-domain operators and 17 activation QDQ operators around PPQ regions. See `xslim capabilities --json` for the lists. Integer domains share a scalar scale and zero point. Index, shape and normalization parameters retain their types. MaxPool with indices and normalization with additional outputs are excluded from these extensions. Recheck provider assignment and metrics because new boundaries can change fusion.

### Check a MaxPool fallback

For a ResNet50 export on x86-64 with ORT 1.31.1 and SpacemiT EP 2.1.0-a5, the expanded static policy placed one INT8 MaxPool on CPU. After confirming the assignment, adding this rule under `precision_policy.rules` kept that pool floating and allowed `validate --cpu-fallback forbid` to pass for the sampled shape.

```json
{"id":"keep_pool","match":{"op_type":"MaxPool"},"use":"preserve","locked":true}
```

Use a unique node name in place of `op_type` to limit the override to one pool. Skip the rule if it does not match your graph. Run validation again on the intended device, library and shapes.

## Propagate activation domains in v3

Set `quantization_parameters.propagate_domains` to `true` to let compatible static nodes reuse an activation's scale, zero point and storage type. The default is `false`. The option is independent of weight and bias quantization. The selected profile, scalar activation dtype and lock checks apply to each edge. A rewrite cannot remove a public value or change another consumer of the bypassed edge.

- With an eligible private Conv or Add output, a ReLU followed by a quantizer whose lowest code represents zero can use that quantizer for saturation.
- For a private QDQ followed by `Clip(0,6)` and another quantizer, XSlim can keep just the output quantizer when its representable interval starts at zero and ends at or below six. The bounds must be constant scalar initializers. This removes rounding before the clamp. Dynamic bounds, a wider output range or an exposed preactivation keep the original boundary.
- At a residual Add input, a second private QDQ can reuse the decoded upstream grid. Each branch keeps its own scale. A shared upstream branch remains available to its other consumers. A byte-preserving layout operation can also supply the grid.

The pass runs after static region assembly and before progressive calibration observes subsequent regions. The original activation name identifies the retained QuantizeLinear. Its report representation is `relu_saturation` or `relu6_saturation`. `domain_propagation` lists counts and actions. Region entries marked `removed` describe discarded calibration boundaries. `calibrated_tensor` records the original observation when the live input changes.

Dropping an intermediate rounding step may change predictions. Compare the two artifacts on the same held-out data and verify actual EP placement and timing. Node counts alone cannot predict speed. For the ResNet50 setup above, apply the same MaxPool preservation rule to both policies.

### Lock specific nodes

On a graph with static Add nodes, keep `propagate_domains` enabled and lock those Add nodes to the same static profile for a control run. This keeps the original residual grids while allowing independent ReLU6 patterns elsewhere. Use the profile name in your policy. The following example uses the built-in `static_int8` preset.

```json
{
  "preset": "static_int8",
  "rules": [
    {"id": "keep_add", "match": {"op_type": "Add"}, "use": "static", "locked": true}
  ]
}
```

Insert this object as `precision_policy`. Lock `Clip` instead to test residual propagation separately in a ReLU6 model. Only use rules that match your graph. Compare both runs against the original calibration and the combined rewrite.

To vary only one kind of rewrite, use `"propagate_domains": ["relu6"]` or `["residual"]` directly. The activation following a residual Add can then fold independently of grid reuse on the Add inputs. A lock protects the entire node and can also prevent a neighboring rewrite. For comparisons by rewrite kind, prefer the named settings.
