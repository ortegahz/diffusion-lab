# Skill Registry · diffusion-lab（3 个工程专用 skill）

> **定位**：本目录是「怎么做」（SOP / 判据 / 规程）的**唯一真值**；`memory/` 是「做过什么 / 当前是什么」（事实）。
> 事实进 memory，方法进 skill —— 不要在 skill 里写实验历史，也不要在 memory 里写操作步骤。
> 单一真值：每个 skill 的正文都在 `skills/<name>/SKILL.md`，本文件只做索引与触发入口，不复制正文。

## 1. 三个 Skill 速查

| # | Skill | 职责（一句话） | 典型触发语 |
|:--|:--|:--|:--|
| 1 | `diffusion-data-curator` | 训练/评测数据集与 caption 治理：去重、分辨率桶、caption 清洗、来源与许可留痕 | "接数据集" / "去重" / "caption 清洗" / "分辨率桶" / "许可" |
| 2 | `sampler-gatekeeper` | 采样器与评测正确性闸门：种子/步数/η/shift 记录、确定性自检、指标同源可比 | "采样评测" / "这个数能不能比" / "复现了吗" / "确定性自检" |
| 3 | `sd35-runner` | SD3.5（MMDiT + rectified flow）落地规约：文本编码器栈、pooled/seq 嵌入、sigma shift、分辨率桶、LoRA/微调守卫 | "SD3.5 落地" / "build_pipeline" / "sigma shift" / "LoRA" |

## 2. 路由指南（典型任务 → 该调哪个）

| 任务形态 | 调用链 |
|:--|:--|
| 新数据集接入 / caption 治理 / 许可留痕 | `diffusion-data-curator` |
| 采样器 / 评测数字能不能信 | `sampler-gatekeeper` |
| SD3.5 权重 / pipeline / 微调落地 | `sd35-runner` → `sampler-gatekeeper` |
| 完整 SD3.5 落地链 | `sd35-runner` → `sampler-gatekeeper` |

## 3. 源路径 / 部署路径 / 同步命令

| Skill | 源路径（唯一编辑源） | 部署路径（两份） | 同步命令 |
|:--|:--|:--|:--|
| `diffusion-data-curator` | `skills/diffusion-data-curator/SKILL.md` | `<repo>/.codex/skills/diffusion-data-curator/` + `~/.codex/skills/diffusion-data-curator/` | `bash skills/install_project_skills.sh`（校验：`--check`） |
| `sampler-gatekeeper` | `skills/sampler-gatekeeper/SKILL.md` | `<repo>/.codex/skills/sampler-gatekeeper/` + `~/.codex/skills/sampler-gatekeeper/` | `bash skills/install_project_skills.sh`（校验：`--check`） |
| `sd35-runner` | `skills/sd35-runner/SKILL.md` | `<repo>/.codex/skills/sd35-runner/` + `~/.codex/skills/sd35-runner/` | `bash skills/install_project_skills.sh`（校验：`--check`） |

## 4. 安装与自检

```bash
cd /run/media/manu/3061aec8-10bf-45ee-abd2-03ec85b7f084/workspace/diffusion-lab
bash skills/install_project_skills.sh             # 部署到 repo 级 + 用户级（只新增，绝不覆盖已存在的不同内容）
bash skills/install_project_skills.sh --check     # 只比对不改；全绿 exit 0
```

- 白名单：只含上面的 3 个 name（见 `skills/install_project_skills.sh`）。
- 根只挂 `<repo>/.codex/skills` 与 `${CODEX_HOME:-$HOME/.codex}/skills`（不碰 ~/.agents、~/.minimax、其他 skill 目录）。
- 硬性守卫：目标已存在且内容不同 ⇒ 跳过 + 打印警告，**绝不覆盖**。
- 部署副本禁止直接编辑；只改 `skills/` 源，改完重跑安装与 `--check`。
- skill 只在 Codex **新会话启动**时载入；新装 / 新改需新会话。

