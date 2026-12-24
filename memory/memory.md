# diffusion-lab · 事实主档（memory.md）

> 只写已核实事实。方法 / SOP → `skills/`；铁律正文 → `memory/rules.md`；启动摘要 → `memory/memory_compact.md`。
> 阅读顺序：memory_compact.md → rules.md → memory.md。

## 2026-12-24 · 建仓记录

### 目的

- 新建独立扩散模型研究工程 `diffusion-lab`，方向 DDPM / DDIM / SD3.5。
- 建仓日期：2026-12-24；工程根：`workspace/diffusion-lab/`（独立 git repo）。

### 布局

- `src/diffusion_lab/`：`schedules.py`（纯 stdlib）、`ddpm.py` / `ddim.py` / `flow.py`（numpy）、`models/toy_unet.py`、`sd35.py`、`utils/{seeding.py,threads.py}`
- `scripts/`：`check_env.py` / `plan_run.py` / `sample_sd35.py` / `verify_project.py`
- `tests/`：`test_schedules.py` / `test_ddpm_ddim.py` / `test_flow.py` / `test_sd35_guard.py`
- `docs/`：`00-工程总览与目录约定.md` / `01-采样器数学口径.md` / `02-SD35-落地须知.md`
- `memory/`（事实层）｜`skills/`（3 个工程专用 skill，方法层）｜`.codex/skills/`（部署副本）
- `AGENTS.md` / `README.md` / `CMDS.md` / `pyproject.toml` / `.gitignore`

### 依赖分层决策（硬约定）

- `schedules.py`：**纯 stdlib**（不许 import numpy / torch）
- 采样张量运算（`ddpm.py` / `ddim.py` / `flow.py`）：**numpy**
- 模型与 SD3.5（`models/toy_unet.py` / `sd35.py`）：**惰性 import torch + diffusers**（模块 import 时不拉 torch；`build_pipeline` 先校验本地路径再 import）
- `__init__.py`：import 时不拉 numpy / torch

### 实测环境事实（2026-12-24）

- workspace 根不是 git repo，每个子目录是独立 repo
- /usr/bin/python3 = 3.14.4，无 numpy / torch / diffusers / pytest
- ~/anaconda3/bin/python = 3.14.6，有 numpy 2.4.6 + pytest 9.0.3，无 torch
- ~/anaconda3/envs/uav/bin/python = 3.12.16，有 numpy 2.5.5，无 torch / pytest
- 全机无 torch ⇒ models/ 与 sd35.py 只能 compileall 语法检查 + 逻辑 guard 单测
- 验收统一用 ~/anaconda3/bin/python

### 验收口径（2026-12-24）

- `~/anaconda3/bin/python -m unittest discover -s tests -v` → 全绿（torch 相关 skip）
- `~/anaconda3/bin/python -m compileall -q src tests scripts memory/tools` → 语法全过
- `~/anaconda3/bin/python scripts/check_env.py` → 打印环境可用性
- `~/anaconda3/bin/python scripts/verify_project.py` → 汇总 PASS/FAIL
- `python3 memory/tools/memory_lint.py` → 退出码 0
- `bash skills/install_project_skills.sh --check` → 源/部署 md5 全绿
- `git status --porcelain | head -40` → 只有未跟踪文件；无 commit

### 建仓验收结果（2026-12-24）

- `~/anaconda3/bin/python -m unittest discover -s tests -v` → Ran 42 tests, OK（anaconda python 有 numpy 全跑）
- `/usr/bin/python3 -m unittest discover -s tests -v` → Ran 42 tests, OK (skipped=19)
- `~/anaconda3/bin/python -m compileall -q src tests scripts memory/tools` → exit 0
- `~/anaconda3/bin/python scripts/verify_project.py` → SUMMARY PASS 4/4
- `python3 memory/tools/memory_lint.py` → PASS（0 失败）
- `bash skills/install_project_skills.sh --check` → exit 0（3 skill × 2 根 md5 全一致）
- `ls -A ~/.codex/skills | wc -l` → 23（20 → 23，新增 3 个）
- `git status --porcelain` → 11 条未跟踪顶层项，无 commit

### Open questions

- 见下一节 `## 未确认（待用户提供）`：服务器地址 / GPU 板卡 / 数据集路径 / SD3.5 权重路径 / HF token 变量名 / 具体超参（shift / sigma 调度 / 分辨率桶 / 文本编码器组合 / 训练步数）/ 项目名是否叫 diffusion-lab。

## 未确认（待用户提供）

> 以下均为**未确认**，不得当事实引用、不得写死数字。每条给可直接使用的候选文本，用户确认后回写本文件。

| # | 未确认项 | 状态 | 可直接使用的候选文本 |
|:--|:--|:--|:--|
| 1 | 服务器地址 | 未确认 | `DIFFUSION_SERVER_HOST=<待确认>`；`ssh <user>@<host> -p <port>` |
| 2 | GPU 板卡 | 未确认 | `DIFFUSION_DEVICE=<待确认>`；`DIFFUSION_GPU_IDS=0` |
| 3 | 数据集路径 | 未确认 | `DIFFUSION_TRAIN_DATA=/path/to/dataset`；`DIFFUSION_EVAL_DATA=/path/to/eval_dataset` |
| 4 | SD3.5 权重路径 | 未确认 | `DIFFUSION_SD35_WEIGHTS=/path/to/stable-diffusion-3.5-large` |
| 5 | HF token 变量名 | 未确认 | `HF_TOKEN`（候选） |
| 6 | 具体超参（shift / sigma 调度 / 分辨率桶 / 文本编码器组合 / 训练步数） | 未确认 | `DIFFUSION_SHIFT=<待确认>`；`DIFFUSION_SIGMA_SCHEDULE=<待确认>`；`DIFFUSION_RESOLUTION_BUCKETS=<待确认>`；`DIFFUSION_TEXT_ENCODERS=<待确认>`；`DIFFUSION_TRAIN_STEPS=<待确认>`（落地前从本地 scheduler config / model_index.json 读） |
| 7 | 项目名是否叫 diffusion-lab | 未确认 | `DIFFUSION_PROJECT_NAME=diffusion-lab`（暂用候选；可改名） |

