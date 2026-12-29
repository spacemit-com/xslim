# dsh、Codex 与 Claude Code 的 XSlim 调优插件

[English](README.md)

三个宿主共用 [xslim-tune 技能](xslim/skills/xslim-tune/SKILL.md)，通过本机的 XSlim CLI 执行工作流。插件不包含模型权重或运行时依赖。以下命令从 XSlim 仓库根目录执行。宿主能通过 PATH 调用引擎后，复制出的插件目录也可独立使用。

```bash
python -m pip install .
xslim capabilities --json
```

先核对实际引擎版本与 `config_versions`（混合命名策略需包含 3）。每个宿主选择一种安装方式，安装后重开会话。

## 仅在当前工程启用

将 `PROJECT` 设为目标工程根目录，通常是最近的 Git 根。安装器只复制一份 Skill，按需创建子目录，拒绝覆盖用户修改或跟随重定向路径。用户全局配置保持不变。`--host all` 可准备三个目录，也可仅选所需宿主。

```bash
python plugins/install.py --host dsh --project "$PROJECT"
```

| 宿主 | 在目标工程内生成的文件 |
|---|---|
| `dsh` | `.dsh/skills/xslim-tune/SKILL.md` |
| `codex` | `.agents/skills/xslim-tune/SKILL.md` |
| `claude` | `.claude/skills/xslim-tune/SKILL.md` |

dsh 的当前 profile 需加载文件系统 Skill 提供器。其他宿主能否发现工程内 Skill 取决于版本、配置与项目信任设置。如未发现，请使用下方原生插件。卸载时先核实本地改动，再仅删除对应的 `xslim-tune` 目录。

## 原生插件安装

Codex 需要保留本地 marketplace 目录。

```bash
codex plugin marketplace add "$PWD/plugins"
codex plugin add xslim@xslim-local
codex plugin list --marketplace xslim-local --json
```

Claude Code 可以使用 `claude --plugin-dir "$PWD/plugins/xslim"` 临时加载，也可通过以下命令持久安装。

```bash
claude plugin validate --strict "$PWD/plugins/xslim"
claude plugin marketplace add "$PWD/plugins"
claude plugin install xslim@xslim-local
claude plugin list --json
```

复制 marketplace 时要保留隐藏清单目录。原生插件安装命令会在所选宿主登记插件，项目安装器不会调用这些命令。隔离试用时可指定临时 `CODEX_HOME` 或 `CLAUDE_CONFIG_DIR`。

## 第一次使用

请 Agent 使用 `xslim-tune` 检查浮点 ONNX 模型，对比可行的精度路线，并列出缺少的数据和板端证据。原生 Claude 插件的技能名称为 `xslim:xslim-tune`。核实报告中的任务目标和目标机身份。处理保密项目时可在启动前指定 `XSLIM_KNOWLEDGE_MODE=isolated`。模型能否运行、业务精度、目标机实测与分享授权需要分别核实。参见[本地知识库说明](../doc/knowledge_zh.md)。
