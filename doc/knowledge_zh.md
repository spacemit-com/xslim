# 量化配方与本地证据

[English](knowledge.md)

Recipe 为量化提供可复用的起点。模型画像将结构角色绑定到原图节点 ID。每次改动都要通过实验验证，推荐策略不能覆盖用户锁、精度限制或目标能力。

## 检索与展开

```bash
xslim recipe list --json
xslim recipe inspect patterns/se-gate --json
xslim recipe match -i model.onnx --route static --capabilities fp16,local_replay --json
xslim recipe apply -i model.onnx --route static --recipe base/static --recipe patterns/se-gate --capabilities fp16,local_replay --json
xslim recipe validate --recipe-file draft.json --json
xslim knowledge search --query matmul --lang zh --json
```

除 `-i` 外，还可选择 `--profile profile.json` 或指定包含 `model_profile.json` 的 `--workspace run`。匹配结果包含 `matched`、`excluded` 或 `uncertain`，并返回摘要、缺少的能力及角色绑定。根据引擎与目标环境提供能力列表，条件未知时需检查后再应用。内置的 `base/static`、`base/dynamic`、`base/none` 与 `patterns/se-gate` 都是草稿，未宣称模型实测收益。

`recipe apply` 在 `result` 中返回全新的 v2 配置片段。补齐模型及相应的校准输入，先核对用户约束，再将合并后的配置交给 `plan`。单独使用结构配方时，其余浮点计算默认 FP32。每次最多组合一份基础配方和多份结构、模型建议。模型专项建议优先于结构建议，同层冲突需要分开试验。复现时保存具体计划与配方摘要。`tuning` 中只允许已登记的实验描述，不执行内嵌程序。

## 登记配对测量

试验身份包含执行环境。同一候选的 CPU 和板端结果分别登记，同一环境中同一试验出现相互矛盾的结果时需要复核。

对可以归因的单项精度修改，使用 `KnowledgeStore.record(event)` 或 `xslim knowledge extract --event event.json --json`。每项指标单独记录一个事件。

| 字段 | 约定 |
|---|---|
| `run_id`、`trial_id`、`model_fingerprint` | 稳定的运行与试验 ID，实际模型 SHA-256 十六进制摘要 |
| `route`、`pattern`、`role` | 路线 `static`、`dynamic` 或 `none`，以及已识别的结构和角色，如 `squeeze_excitation` / `gate` |
| `previous`、`use` | 该路线内两个不同的精度，取 `int8`、`fp16` 或 `fp32` |
| `metric`、`metric_name` | 指标类别 `task`、`numeric`、`operator`、`block`、`latency` 或 `memory`，以及具体指标名 |
| `direction`、`tolerance` | `maximize` 或 `minimize`，以及与指标同单位的非负平局容差，默认 0 |
| `environment` | 实际硬件、运行时、版本和运行选项的组合身份 |
| `baseline`、`candidate` | 包含有限 `value`、正整数 `sample_count` 和一致 `protocol_id` 的对象。协议身份需绑定样本、前后处理、指标与测量流程 |
| `status` | 有效配对测量标为 `ok`。`pending`、`timeout`、`offline`、`invalid`、`failed` 均不投票 |

调用者负责核验数据身份、实际运行环境和变更归因。知识库可检查声明的元数据，不能证明来源。禁止把最终留出集用作调优输入，禁止用输出一致性宣称业务精度改善。

## 复用、回滚与导出

```bash
xslim knowledge search --route static --metric numeric --metric-name nmse --environment "$ENV_ID" --profile profile.json --capabilities fp16 --json
xslim knowledge candidates --json
xslim knowledge show --id "$ENTRY" --history --json
xslim knowledge rollback --id "$ENTRY" --revision "$PREVIOUS" --expected-revision "$CURRENT" --json
xslim knowledge export --id "$ENTRY" --output contribution --json
xslim knowledge validate --json
```

工作区的 `prepare` 在当前隔离范围内按结构和 CPU 调优环境自动检索，`evaluate` 对可归因的单角色修改自动记录可比证据。单个模型的重复测量不增加独立模型数。单模型正证据记为 `observed`。超过一个独立模型的正证据且没有反例时进入本地 `recommended`。同一试验 ID 的测量结果发生冲突时隔离对应观察。反例或冲突触发 `recheck`。只有无效或平局结果时保持 `candidate`。回滚保留原始事实并从旧修订创建新分支。复用前仍需核对证据类别与适用条件。

默认目录为 `$XDG_DATA_HOME/xslim/knowledge` 或 `~/.local/share/xslim/knowledge`，可用 `XSLIM_KNOWLEDGE_HOME` 覆盖。`--mode` 与 `XSLIM_KNOWLEDGE_MODE` 取更严格值。默认 `shared_local` 仅存本机密钥派生的身份、结构术语与计数。`project --project PATH` 按项目根隔离数据库并禁止导出。`isolated` 跳过长期写入与本地推荐，仍可显式查看内置资源。

导出仅在新的本地目录生成草稿，排除客户原文、权重、样本文件、原始指标、机器身份和模型摘要，不上传。原始证据留在项目内。共享贡献须有获准来源、可复现实验或反例，经过独立验证与评审。离线格式检查不能代替事实核验或发布审批。

## 按卷积权重规模生成 INT8 对照

`base/conv-budget` 是待复验的静态配方。先从本版 `inspect` 生成画像，旧画像未记录卷积权重规模。

```bash
xslim inspect -i model.onnx -o profile.json --json
xslim recipe match --profile profile.json --route static --capabilities fp16 --json
xslim recipe apply --profile profile.json --recipe base/conv-budget --conv-weight-fraction 0.35 --capabilities fp16 --json
xslim knowledge search --query conv-budget --lang zh --json
```

按每个标准域 Conv 的不可覆盖浮点 initializer 的元素数降序排列，同规模保持原图顺序。选择累计达到目标比例的最短前缀。每次使用同一权重的卷积按节点分别计入。比例取 (0,1]，省略时为 0.35。它度量可选卷积的权重规模，不等同于模型总参数占比、计算量或板端收益。结构规则可以覆盖基础建议。检查最终 `plan.coverage` 和实际导出。

返回的 `result` 为配置片段，补齐模型与真实静态校准数据后再规划。先比较 FP32、FP16 和通用静态方案，预算允许时尝试 0.15、0.35、0.55、0.75 等比例，优先保留满足任务指标的候选。对敏感分类投影使用同一父计划的逐组恢复实验。小样本排名仅用于初筛，先冻结，再在未参与选型的数据上复核。
