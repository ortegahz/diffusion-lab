# diffusion-lab — DDPM / DDIM / SD3.5 扩散模型研究工程

> 2026-12-24 建仓 · 状态：**骨架已搭，未训练 / 未推理 / 未评测 / 无权重 / 无数据集**

## 这是什么

一个**独立、从零建起**的扩散模型研究工程：DDPM / DDIM 的调度器数学与采样器实现、rectified-flow（SD3.5 口径）的数学核心、SD3.5 的本地化落地入口与守卫。

- **依赖分层**（硬约定）：`schedules.py` 纯 stdlib → `ddpm.py` / `ddim.py` / `flow.py` numpy → `models/` / `sd35.py` 惰性 import torch + diffusers。
- **全机无 torch / diffusers**（2026-12-24 实测）⇒ 模型层只做 `compileall` 语法检查 + guard 单测。
- **memory 体系**：`memory/memory.md`（事实）＋ `memory/rules.md`（铁律）＋ `memory/memory_compact.md`（启动摘要）。
- **工程专用 skill（3 个）**：`diffusion-data-curator` / `sampler-gatekeeper` / `sd35-runner`（源 `skills/`，部署 `.codex/skills/` + `~/.codex/skills/`）。

## 快速开始（cwd = 本目录）

```bash
cd /run/media/manu/3061aec8-10bf-45ee-abd2-03ec85b7f084/workspace/diffusion-lab

~/anaconda3/bin/python scripts/check_env.py                 # 看 python/numpy/torch/diffusers 可用性
~/anaconda3/bin/python -m unittest discover -s tests -v     # 42 个单元测试
~/anaconda3/bin/python scripts/verify_project.py            # 一键汇总（unittest + compileall + memory_lint + skills --check）
```

全部命令见 [`CMDS.md`](CMDS.md)（唯一命令索引）。

## 目录（一层）

| 路径 | 一句话 |
|:--|:--|
| `AGENTS.md` | 工程级规则（与 workspace AGENTS.md 合并生效） |
| `src/diffusion_lab/` | `schedules.py` / `ddpm.py` / `ddim.py` / `flow.py` / `sd35.py` / `models/toy_unet.py` / `utils/` |
| `scripts/` | `check_env.py` · `plan_run.py` · `sample_sd35.py` · `verify_project.py` |
| `tests/` | `test_schedules.py` · `test_ddpm_ddim.py` · `test_flow.py` · `test_sd35_guard.py` |
| `docs/` | `00-工程总览与目录约定.md` · `01-采样器数学口径.md` · `02-SD35-落地须知.md` |
| `memory/` | 事实层：`README.md` / `memory.md` / `memory_compact.md` / `rules.md` / `archive/` / `tools/memory_lint.py` |
| `skills/` | 方法层唯一编辑源：3 个 skill + `REGISTRY.md` + `install_project_skills.sh` |
| `.codex/skills/` | 部署副本（gitignore；只由 install 脚本写） |

## 新会话 / 新 agent 的阅读顺序

1. `AGENTS.md`（工程规则）
2. `memory/memory_compact.md` → `memory/rules.md` → `memory/memory.md`
3. `skills/REGISTRY.md`（3 个 skill 怎么选）
4. `docs/01-采样器数学口径.md` / `docs/02-SD35-落地须知.md`

## 未确认（待用户提供，不许当事实）

服务器地址、GPU 板卡、数据集路径、SD3.5 权重本地路径、HF token 变量名、具体超参、项目名 —— 见 `memory/memory.md` 的「未确认（待用户提供）」小节（含可直接使用的候选文本）。
