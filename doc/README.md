# XSlim documentation

[中文版](README_zh.md) | English

XSlim provides post-training quantization for floating-point ONNX models on SpacemiT hardware. Convert a model with a JSON policy through the Python API or CLI, or ask an agent to tune within accuracy, latency and budget constraints.

## Start here

- [Installation and quick start](../README.md) covers direct conversion, versions and compatibility. Existing 2.1.x configurations still work.
- Open [the interactive guide to XSlim and Agent Mode](../docs/index.html) in a browser from a local checkout. Select a host, compose a request, compare precision routes and follow the delivery steps.
- Follow the [2.2.0 development workflow](agent_workflow.md) from the first session through data preparation, workspaces, target checks, independent replay and troubleshooting.

## Find a guide by task

| Task | Reference |
|---|---|
| Enable the skill in dsh, Codex or Claude Code | [Installation and host discovery](../plugins/README.md) |
| Set precision, locks and fallback order | [Configuration reference](configuration.md) · [Examples](examples.md) |
| Prepare inputs, goals and precision policies | [Sample preparation](../samples/README.md) · [V2 samples](../samples/v2/) |
| Partition static subgraphs and select boundary inputs | [Static regions and calibration data](static_region.md) |
| Locate errors and screen calibration parameters | [Accuracy tuning](accuracy_tuning.md) · [Calibration and attribution](calibration_v2.md) |
| Choose task or numerical acceptance and check device evidence | [Evaluation and target measurements](evaluator_v2.md) |
| Match recipes, retain counterexamples and review shared contributions | [Recipes and local knowledge](knowledge.md) |

The configuration reference also covers legacy precision levels, decode fusion, ONNX Function preservation, operator compatibility and protection against repeat quantization.
