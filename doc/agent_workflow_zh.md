# 2.2.0 开发版工作流

[English](agent_workflow.md) · [插件安装](../plugins/README_zh.md) · [样例](../samples/v2/)

Agent 选择实验和预算。XSlim 解析策略、转换模型、记录证据并复现。初次使用先检查 `xslim capabilities --json`。无 `schema_version` 与 `precision_policy` 的旧配置继续走 2.1.x 入口。

## 直接转换

在安装好的环境里准备 `model.onnx`，把样例 `float.json` 放在同一目录执行。公开 I/O 保持不变。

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

`plan` 只读取源图，检查规则和转换能力。`quantize` 在副本上执行，写出 ONNX、`candidate.plan.json` 和 `candidate.report.json`。Python 转换入口继续返回 ModelProto。输出应指向新的位置。图检查通过只能说明结构契约满足，运行时精度仍需取证。

## 持久工作区

`--workspace run` 和 `--workspace=run` 都选择工作区模式。局部搜索在每次实际评测开始时扣减预算，包括基线和中断的评测。命中缓存不重复扣减。

选用 [数值目标](../samples/v2/goal-numeric.json) 或 [分类目标](../samples/v2/goal-task.json)或 [COCO 检测目标](../samples/v2/goal-coco.json) 并另存为 `goal.json`。样例中的设备、名字、阈值、预算和形状都需在实验前按实际合同确定。源模型和数据必须来自自己的工程。`inputs` 的 tuning、validation、可选 calibration 是文件清单，清单内路径相对清单文件解析。预处理后的输入保留完整形状和类型。最终验证集必须独立。详见[评测协议](evaluator_v2_zh.md)。

```bash
xslim prepare --goal goal.json --json
xslim plan --workspace run -c float.json --json
xslim quantize --workspace run --json
xslim evaluate --workspace run --json
xslim status --workspace run --json
xslim resume --workspace run --json
xslim compare --workspace run --json
```

`prepare` 要求新目录。单写者锁保护任务，`status` 和 `compare` 读取最近的原子快照。`current` 是当前计划摘要。计划绑定源图、配置和节点，修改后重新规划。`quantize` 在相同条件下验证完整性并复用已有候选。失败的已启动转换计入预算。`full_conversions` 和 `board_trials` 各保留一个名额用于定型。计时包含暂停时间。状态记录不可作为跨版本稳定格式。

增量修改使用 `plan --workspace run --patch patch.json --json`。补丁包含 `schema_version: 1`、来自当前计划的 `base_plan_digest` 和 `overrides` 数组。每项写入 `group_id` 与 `use`。过期计划、硬锁和不允许的精度会被拒绝。首版按原图节点生成组 ID，静态区域可以包含多个组。结构变化时重新检查图。

```bash
xslim analyze --workspace run --mode sensitivity --restore fp32 --max-trials 3 --json
xslim search-local --workspace run --request search.json --json
```

前一个命令从同一父方案独立恢复精度，按既定的调优指标比较实际候选。可用 `--groups` 传入逗号分隔的组 ID。它消耗局部与完整转换预算，保留父指针不变，逐项查看未测量和失败结果。后一个命令执行[局部搜索](calibration_v2_zh.md)，可只提供已采集的局部数据。复杂模型建议先局部筛选。当前缓存复用完整候选与单次校准的边界，尚未实现跨试验的通用后缀调度。工作区能检查直接重复的输入；数据来源、重切批和派生子图数据仍需调用者隔离。

`prepare` 的 `recommendations` 按允许路线返回匹配当前结构与 CPU 调优环境的本地草稿。建议不改变当前计划，也不能解除用户锁。可归因于单个结构角色的父子候选，在两次可比的调优评测后按作用域登记观察。目标文件的 `knowledge.mode` 支持 `shared_local`、`project`、`isolated`。环境可进一步收紧范围。详见[知识库](knowledge_zh.md)。

## 目标设备与交付

在具备真实 SpacemiT EP、目标数据与相同源模型的本机执行。设备别名仅做记录。下列命令不会连接远端机器。转移目录后请保持路径绑定有效。

```bash
xslim evaluate --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim benchmark --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim finalize --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim export --workspace run -o delivery --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
xslim verify --manifest delivery/manifest.json -i model.onnx --goal goal.json --ep-lib "$SPACEMIT_EP_LIB" --json
```

评测、计时与定型默认使用当前候选，也可通过 `--candidate` 传入已转换的计划摘要。CPU 结果仅用于诊断。`finalize` 冻结候选，独立使用原模型、冻结的图布局与变更权重重建，并核对产物摘要，随后运行留出集验收和设备实测。无业务标签的数值交付明确标注 **业务精度未验证**。缺少设备或实际内核精度证据时保持待验证。进入留出验收后本轮禁止改选。

仅通过验收的候选可 `export`，交付目录含模型、冻结参数、清单、计划、精度报告、验收和摘要。`replay` 也可以使用工作区候选的 manifest，在没有 Agent 和知识库时离线重建。`config.resolved.json` 是解析摘要，完整复现需同时提供原模型、清单和冻结文件。`verify` 仅接受已验收的交付和相同的目标及数据身份。

CLI 返回 `schema_version`、`state`、`result` 和 `errors`。退出码 2 表示请求问题，3 表示待补证据，4 表示未达标，5 表示执行失败。诊断或本地测量命令完成后应检查 `passed`、`device_verified` 及各项证据。只有 `delivered` 表示整体验收成功。
