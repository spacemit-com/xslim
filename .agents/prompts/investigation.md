---
description: 只读定位量化误差、运行失败、回退、时延变化及历史经验适用范围
argument-hint: "<现象、版本与可用证据>"
---

对「$@」执行只读调查。遵循 `.agents/shared/delegation.md`、`.agents/shared/run.md`、
`.agents/shared/evidence.md` 和 `.agents/shared/risk.md`。
本次 run 目录为 `.agents/workspace/review-<slug>-<yyyymmdd>/`。

1. 锁定原模型、实际命令、输入、产物、运行库版本和首次异常。区分提交与工作区。
2. 从 CLI 到目标运行时逐段检查。需要代码定位时使用 `codebase-scout`，有真实精度输入时由
   `accuracy-analyst` 核对基线与本层、上游误差。检查同一图中是否有用户没有要求的精度回退。
3. 得到机制线索后查 `.agents/skills/experience-management/SKILL.md`，用最小能推翻当前判断的实验排除混杂。
4. 把已证实问题、可疑机制、反例、验证缺口分开写入 `review.md`。只读调查不更新共享经验。
5. 在 `handoff.md` 记录实际验证与缺失条件。已授权修复时，再依受影响接口选择量化或图改写工作流。
