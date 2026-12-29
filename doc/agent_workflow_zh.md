# 3.0 Agent 工作流

[English](agent_workflow.md) · [插件安装](../plugins/README_zh.md) · [样例](../samples/v2/)

Agent 选择实验和预算。XSlim 解析策略、转换模型、记录证据并复现。初次使用先检查 `xslim capabilities --json`。无 `schema_version` 与 `precision_policy` 的旧配置继续走 2.1.x 入口。

## 首次使用 Agent 模式

在包含 `plugins/` 的 XSlim 3.0 源码根目录安装。将 `PROJECT` 设为已有的模型工程目录。
`--host` 可选 `codex`、`dsh`、`claude` 或 `all`。宿主发现技能的条件见[安装指南](../plugins/README_zh.md)。

```bash
PROJECT=../my-model
python -m pip install .
xslim capabilities --json
python plugins/install.py --host codex --project "$PROJECT"
```

检查返回的 `result.version`、`config_versions` 和 `workspace_commands`。在模型工程里重开会话，确保宿主使用同一个 Python 环境。先让 Agent 执行一次只读检查。

> 请用 xslim-tune 检查 model.onnx 和现有的预处理、评测代码。列出输入输出名称、类型、动态维度、可用精度路线和缺少的验证材料。先不要转换模型。

### 确定目标和数据

准备原始浮点 ONNX 及其外部权重。v2 要求模型可载入内存且序列化后小于 2 GB。Agent 可以起草目标与候选配置。请把实际路径、预处理、目标设备与不可更改的约束交代清楚。

| 文件 | 负责的内容 | 检查方法 |
|---|---|---|
| `goal.json` | 本次实验的验收条件，`schema_version: 1` | 核实允许的 `routes`、准确率指标与单位、性能约束、设备、输入形状和预算 |
| `float.json`、`static.json` 或 `dynamic.json` | 单次转换的精度策略，`schema_version: 2` | 每个方案选一种 `precision_policy.int8_mode`，设置默认精度、回退顺序与需要锁定的组 |
| `data/calibration.txt` | 静态 INT8 子图的校准样本 | 目标与策略需指向同一份清单。纯浮点和动态路线无需静态校准 |
| `data/tuning.txt` | 筛选和比较候选的真实输入 | 在样本、预处理、输入形状与线程设置一致时比较 |
| `data/validation.txt` | 定型后才用于验收的独立输入 | 按原始样本隔离，重新编码、裁切或分批的数据可能仍来自同一张原图 |

每行填写一个相对清单位置的文件路径。单输入使用 NPY，多输入使用键名匹配模型输入的 NPZ。保留完整形状和类型。检查 `inspect` 的 `inputs` 与 `outputs`，将样例中的张量名替换为实际名称，动态维度以部署输入为准。

优先用标签和业务评测。内置评测器覆盖分类 Top-1 和符合[检测输出约定](evaluator_v2_zh.md)的目标检测。其他任务先核对自有评测流程，不能把未经验证的推测当作验收结果。没有标签时，可预先约定各浮点输出相对 FP32 的余弦、NMSE 与近零容差，非浮点输出精确匹配。数值通过仍须注明 **业务精度未验证**。若业务指标是硬约束，缺少相关证据就保留待验证状态。

### 将目标交给 Agent

发送前替换方括号中的内容。Agent 可按预算自行调整方案。给出的容差、设备、数据划分与锁定条件在整个实验中保持不变。

> 用 xslim-tune 优化 model.onnx，沿用 data/ 中的预处理和三份独立清单。目标为 [设备、推理后端和线程数]。相对 FP32，[业务指标和允许变化]，P95 时延不超过 [上限] ms，在 [时间预算] 内尽量降低 P50 时延。保留浮点对照，分别评估适用的 INT8 路线。冻结选定方案后再用独立验证集验收。给出候选差异、未满足的条件和证据，达标后导出模型及复现文件。

后面的命令可用于核查 Agent 进度或手动执行同一流程。Agent 已创建 `run` 时，从 `status` 开始即可。独立转换与持久工作区是两种入口。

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

选用 [数值目标](../samples/v2/goal-numeric.json) 或 [分类目标](../samples/v2/goal-task.json) 或 [COCO 检测目标](../samples/v2/goal-coco.json) 并另存为 `goal.json`。样例中的设备、名字、阈值、预算和形状都需在实验前按实际合同确定。源模型和数据必须来自自己的工程。`inputs` 的 tuning、validation、可选 calibration 是文件清单，清单内路径相对清单文件解析。预处理后的输入保留完整形状和类型。最终验证集必须独立。详见[评测协议](evaluator_v2_zh.md)。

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

## 如何读懂工作区

- `status` 和 `compare` 返回当前快照。用 `result.current` 在 `result.candidates` 中查找当前候选。只有计划而尚未转换时，该候选还没有记录。读取各候选的 `evaluation` 和 `performance`，缺少测量时不要按零值参与排名。
- 对照 `used` 和目标中的预算。局部试验、完整转换和设备试验分别计数。恢复会话时让 Agent 沿用原工作区，`resume` 会核对状态和恢复中断的发布，下一步实验仍由 Agent 或调用者决定。
- 在计划的 `nodes` 中核对 `rules`、`locked`、`precision` 和 `fallback_from`。若 `coverage.status` 为 `no_int8_target`，本次实际采用浮点回退。计划精度不证明目标机执行了相应内核。

## 目标设备与交付

在具备真实 SpacemiT EP、目标数据与相同源模型的本机执行。设备别名仅做记录。下列命令不会连接远端机器。转移目录后请保持路径绑定有效。将 `SPACEMIT_EP_LIB` 设为目标机上的 EP 库路径。

```bash
xslim evaluate --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
xslim benchmark --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
```

对比评测和测速结果后，只有确定选择当前候选时才执行定型。

```bash
xslim finalize --workspace run --ep-lib "$SPACEMIT_EP_LIB" --json
```

确认 `finalize` 返回 `delivered` 后执行导出。复现与复验可在之后分别执行。

```bash
xslim export --workspace run -o delivery --json
xslim replay --manifest delivery/manifest.json -i model.onnx -o rebuilt.onnx --json
xslim verify --manifest delivery/manifest.json -i model.onnx --goal goal.json --ep-lib "$SPACEMIT_EP_LIB" --json
```

评测、计时与定型默认使用当前候选，也可通过 `--candidate` 传入已转换的计划摘要。CPU 结果仅用于诊断。`finalize` 冻结候选，独立使用原模型、冻结的图布局与变更权重重建，并核对产物摘要，随后运行留出集验收和设备实测。无业务标签的数值交付明确标注 **业务精度未验证**。缺少设备或实际内核精度证据时保持待验证。进入留出验收后本轮禁止改选。

仅通过验收的候选可 `export`，交付目录含模型、冻结参数、清单、计划、精度报告、验收和摘要。`replay` 也可以使用工作区候选的 manifest，在没有 Agent 和知识库时离线重建。`config.resolved.json` 是解析摘要，完整复现需同时提供原模型、清单和冻结文件。`verify` 仅接受已验收的交付和相同的目标及数据身份。

CLI 返回 `schema_version`、`state`、`result` 和 `errors`。退出码 2 表示请求问题，3 表示待补证据，4 表示未达标，5 表示执行失败。诊断或本地测量命令完成后应检查 `passed`、`device_verified` 及各项证据。只有 `delivered` 表示整体验收成功。

### 交付目录速查

| 文件 | 用途 |
|---|---|
| `model.onnx`、`report.md` | 部署产物和面向使用者的验收摘要 |
| `manifest.json`、`frozen.pb` | 清单记录源图、交付模型与文件摘要。冻结文件保存重建所需的布局和张量变化 |
| `precision_plan.json`、`precision_report.json`、`config.resolved.json` | 对照计划与实际转换，解释规则命中、量化区域和最终配置。复现时会校验这些文件的摘要 |
| `verify.json` | 核对验收状态、设备、任务精度、性能及数据与目标的绑定 |

交付目录之外还要保留原始模型和外部权重。仅重建用 `replay`，输出路径必须尚不存在。要复核业务指标与设备性能，再准备原目标文件、相同数据和运行环境，执行 `verify`。

### 受阻时如何处理

| 现象 | 下一步 |
|---|---|
| 找不到技能或 `xslim` | 在宿主中检查 `xslim capabilities --json`，核对工程根目录、PATH 和[宿主配置](../plugins/README_zh.md) |
| `UNMATCHED_RULE` 或 `STALE_PLAN` | 重新检查源图节点名与 ID。根据最新的计划摘要生成补丁 |
| `EVIDENCE_MISMATCH` | 检查原模型、清单和数据是否变化。恢复原文件，或为新条件创建独立实验 |
| `pending` | 检查 `result.missing_evidence` 或 `errors`。补齐输入、设备或运行库。若强制要求内核精度证据，当前工作流无法自动提供 |
| `infeasible` | 查看 `accuracy.passed`、`performance.passed` 和失败输出。保留本轮结果，后续选型须另用独立验证数据 |
| `BUDGET_EXHAUSTED` 或 `failed` | 检查预算、`errors` 与 `stop_reason`。保留已发生的开销和失败记录，避免重复消耗同一预算 |

<a id="v3"></a>
## v3 策略工作区

将 [mixed.json](../samples/v3/mixed.json) 和 [goal.json](../samples/v3/goal.json) 复制到浮点模型旁，调整样本清单、标签、输入名、形状、设备和预算。goal 2 声明允许使用的完整 profile 定义。只有 `allow_mixed` 为 true 时才允许同图组合多种 INT8 模式。goal 1 仍用于分别搜索 v2 路线。v2 使用补丁 1，v3 使用补丁 2，外层 JSON 响应版本仍为 1。

```bash
xslim prepare --goal goal.json --json
xslim plan --workspace run -c mixed.json --json
xslim quantize --workspace run --json
xslim analyze --workspace run --mode profiles --profiles compact,fp32 --max-trials 4 --json
```

可用 `--groups` 指定计划中的组 ID，以逗号分隔。每次只修改一个未锁定的组，用调优集测量，当前父计划不变。将候选的 `patch` 对象单独保存，执行 `xslim plan --workspace run --patch patch.json --json`，再执行量化。补丁包含当前 `base_plan_digest`、`schema_version: 2` 和带有 `group_id`、`use` 的 `overrides`。规划器重新核对允许的 profile、数据与区域依赖。`recipe apply --policy-version 3` 可转换兼容的单路线配方。混合和仅权重结果不写入旧单路线知识库。

构建环境变化后需新建工作区。静态区域仅在 profile、片段、校准设置和实际有序边界张量相同时复用，渐进校准包含已转换前驱的影响。冻结回放无需再次校准。目标的 `target.optimization_level` 支持 `disabled`、`basic`、`extended` 和默认的 `all`。逐个形状核对提供者事件和 CPU 回退。要求 EP 时，每个形状桶都必须有 EP 实际执行记录。`cpu_fallback: forbid` 禁止 CPU 回退。没有独立跟踪证据时，内核精度仍为未验证。

要求特定设备时，建议固定 `target.architecture`（如 `riscv64`）、`target.ep_sha256` 和 `target.ort_version`。设备架构、插件或运行时不匹配时，预检会在读取验证集评测前拦截。单独填写 `device_ref` 只能标记设备，无法证明设备身份。

在 3.0 中对比激活粒度时，在目标和策略两处声明[动态量化示例](examples_zh.md#dynamic-token)中的 `whole` 与 `rows`，用 `analyze --workspace run --mode profiles --profiles whole,rows` 配合 `--groups` 选择节点。两者属于同一种动态 INT8 模式。仅授权逐张量不会自动授权逐 Token。粒度和选中策略都参与缓存识别。按部署目标排序时需参考实际回退证据。

### 迁移项目

[迁移命令](frontends_zh.md) 分别转换策略和目标。新建工作区重新规划和验收。`profiles` 搜索保留失败试验及其原因，未通过阈值或零参考导致 NMSE 不可比较的候选不参与排名。工作区只保存能在内存中处理的单文件模型。

<a id="autoquant"></a>
## AutoQuant 自动混合精度搜索

将[目标示例](../samples/v3/autoquant.json)复制到模型目录，按实际模型和数据修改。输入列表中每行是相对列表文件的路径。分类标签是以样本文件名为键、类别整数为值的 JSON 对象。请分别准备调优集和独立验证集。`max_drop=0.005` 表示允许 Top-1 下降 0.5 个百分点。

```bash
xslim autotune --goal autoquant.json --profiles whole,rows,compact,fp32 --max-trials 8 --json
xslim autotune --workspace autoquant-run --profiles whole,rows,compact,fp32 --max-trials 12 --json
```

第一条命令建立工作区。第二条按相同配置恢复，最多累计评估 12 项，包含初始方案、失败项和已完成项。程序按原顺序重放反馈并校验候选产物。更换搜索范围、大小上限、后端或构建环境时，旧测量不会参与新排名。工作区预算跨搜索累计。已封存的工作区不能继续搜索。

新工作区默认从 FP32 开始。也可给出 `-c policy.json` 使用 V3 初始策略，或在已有工作区使用当前计划。搜索先比较全局方案，再按可编辑节点的拓扑顺序二分，依据实测结果累计调整，最后对单组精调。即使浮点方案暂时最快，也会在预算内尝试低精度组合。锁定组、组内允许列表和目标授权始终生效。`allow_mixed=false` 允许同一种动态 INT8 的不同粒度共存，限制静态、动态和仅权重三种算法之间的混用。搜索为启发式，结果只代表已经尝试的方案。

`autotune.json` 中的 `trials` 记录相对初始计划的修改、精度分布、体积和测量结果或失败原因。先检查模型体积和调优集精度，再对过关模型实测各形状延迟。失败、逾期或 NMSE 不可比的候选不能入选。`pareto` 保留在精度、P50、模型字节数三个维度上未被支配的候选。`best_accuracy` 和 `best_latency` 分别优先精度和速度。`best_balanced` 将前沿上三个维度各自按极差归一化，最小化与各维最优值的最大距离。默认 `selected` 使用 `best_latency`，启用性能等价区间后按下文规则复选。这些字段给出候选摘要 ID，模型位于 `candidates/<ID>/model.onnx`。多个目标可能选中同一模型。

未提供 `--ep-lib` 时测量 CPU，结果只用于筛选。`searched` 表示存在可行候选。`infeasible` 表示已试方案没有通过约束。检查 `stop_reason`、`used` 和失败记录。时间预算在各阶段之间检查，单次转换或运行可能超时，超时结果不计入排名。

在目标设备上可用以下命令一次完成设备搜索、封存验收和导出。请给新实验使用独立的工作区，按实际设备固定目标身份。示例中的严格回退策略会淘汰需要 CPU 执行的候选。

```bash
xslim autotune --goal autoquant.json --ep-lib ./libonnxruntime_ep_spacemit.so --finalize -o delivery --json
```

分步操作时先用 `--ep-lib` 搜索，随后运行 `xslim finalize --workspace autoquant-run --candidate <selected> --ep-lib ...`。**当前计划仍指向初始方案，必须显式指定选定的 ID。** 只有 `finalize` 才用验证集计算验收指标。工作区准备和恢复会读取数据以核对指纹与集合重叠。验收失败后不再用同一验证集挑选下一名。只有 `delivered` 状态可以导出。

<a id="domain-search"></a>
## 搜索激活量化域

启用 `--search-domains` 后，AutoQuant 对每个精度方案先测初始配置，再以 `relu`、`relu6`、`residual` 为顺序，依次翻转一项、两项、三项，每个方案最多八个组合。只有存在对应类型且未锁定的静态节点时才枚举该项。FP32 初始方案需等精度搜索选中静态 INT8 后才有可搜索的域。每个方案中表现最好的实测结果用于指导后续精度调整。预算用尽时可能提前停止。

每个实际转换的组合消耗完整转换预算。搜索内出现字节相同的 ONNX 时，记录 `identical_model` 和 `duplicate_of`，不再消耗评测试验，也不因计时波动获得额外名次。每次试验的 `domains` 表示开启的选项，`domain_counts` 表示实际改写次数。`selected_domains` 给出胜出组合，`[]` 表示全部关闭，`null` 表示没有合格候选。用 `selected` 和 `plan` 查看候选 ID 与已解析的配置。续跑时保持相同搜索范围，改变范围将独立排名，工作区预算仍然累计。

<a id="adaptive"></a>
## 性能接近时如何选择

先按精度策略、模型体积、准确率、执行提供程序和各形状的延迟约束筛选。`--latency-tolerance 0.01` 允许所有 P50 不超过最快合格方案 1.01 倍的不同模型入围。区间始终锚定最低 P50，不能通过连续的小差距扩大。区间内优先精度损失最小者。同分时依次比较精度覆盖项与实际量化域改写次数之和、P50、模型字节数和候选 ID，取较小者。该规则用于最终复选，生成候选时仍用初筛延迟反馈。

对于 `classification.top1`，`--initial-samples 64` 指定 `inputs.tuning` 列表前 64 个文件作为首轮。每个文件放一条预处理样本，按固定、有代表性的顺序排列。首轮必须覆盖列表中的全部输入形状。列表剩余部分作为扩样池，与校准集、验证集分开。重复张量会被拒绝。计时始终使用初筛样本，扩样只补测精度。

至少两个方案入围且差距较小时，按共同前缀逐轮翻倍，最多用完整份调优列表。每个候选只推理本轮新增文件。每轮在相同累计样本上重算 Top-1 和相对同一 FP32 参考的下降量。无人达标、领先差距足够、样本用尽或预算不够整轮时停止。只有完成整轮后才更新选择。每个候选每轮额外消耗一次本地或设备试验，保留一次设备试验用于验收。重试可复用身份匹配且已完成的分段。更改初始规模会单独记录初筛历史，仅改性能区间可复用初筛证据。

`trials`、`best_latency`、`best_accuracy`、`best_balanced` 和 `pareto` 对应同一初筛集。`selection` 记录入围候选、毫秒上界、改写数、轮次、停止原因和最终分数。`selected`、`selected_domains`、模型和清单路径指向实际胜出者。只有显式验收才会在独立验证集上计分。超时或未完成的轮次不参与决定。
