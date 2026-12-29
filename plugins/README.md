# XSlim tuning for dsh, Codex and Claude Code

[中文](README_zh.md)

The three hosts read the same [xslim-tune skill](xslim/skills/xslim-tune/SKILL.md). Its workflows use the locally installed XSlim CLI. The plugin contains no model weights or runtime dependencies. The steps below start in the XSlim checkout. A copied plugin directory works independently once the engine is on the host's PATH.

```bash
python -m pip install .
xslim capabilities --json
```

Check the actual engine version and `config_versions` (including 3 for named mixed profiles) in the response. Use one installation method per host, then open a new session.

## Project-only installation

Choose the project root, usually the nearest Git root. The installer copies a single skill, creates missing subdirectories and refuses to overwrite edited content or follow redirected targets. It leaves the user's global configuration unchanged. Use `--host all` to prepare all three directories, or just the host you need.

```bash
python plugins/install.py --host dsh --project "$PROJECT"
```

| Host | Destination inside the project |
|---|---|
| `dsh` | `.dsh/skills/xslim-tune/SKILL.md` |
| `codex` | `.agents/skills/xslim-tune/SKILL.md` |
| `claude` | `.claude/skills/xslim-tune/SKILL.md` |

dsh needs the filesystem skill provider in its active profile. Project skill discovery in other hosts depends on version, profile and project trust. If discovery is unavailable, use the native plugins below. To uninstall a copied skill, remove only the corresponding `xslim-tune` directory after checking for local edits.

## Native plugin installation

For Codex, keep this local marketplace directory available.

```bash
codex plugin marketplace add "$PWD/plugins"
codex plugin add xslim@xslim-local
codex plugin list --marketplace xslim-local --json
```

For Claude Code, load once with `claude --plugin-dir "$PWD/plugins/xslim"` or install persistently with the following commands.

```bash
claude plugin validate --strict "$PWD/plugins/xslim"
claude plugin marketplace add "$PWD/plugins"
claude plugin install xslim@xslim-local
claude plugin list --json
```

Keep hidden manifest directories when copying the marketplace. Native install commands register the plugin with the selected host. The project-only installer never invokes these commands. For an isolated trial use a disposable `CODEX_HOME` or `CLAUDE_CONFIG_DIR`.

## First task

Ask the agent to use `xslim-tune` to inspect a floating ONNX source, compare the legal precision routes and report any missing data or board evidence. For the native Claude plugin the skill name is `xslim:xslim-tune`. Verify the selected goal and device identity in the report. For confidential runs set `XSLIM_KNOWLEDGE_MODE=isolated` before launch. Model execution, task metrics, target measurements and sharing approvals are separate checks. See the [local knowledge guide](../doc/knowledge.md).
