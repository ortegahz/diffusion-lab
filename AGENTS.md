# AGENTS.md — diffusion-lab

> 本文件与 workspace 级 `../AGENTS.md` **合并生效**（workspace 管跨项目通用约定，本文件管本工程）。
> 工程定位：**DDPM / DDIM / SD3.5 扩散模型研究与落地**（新建 2026-12-24）。
> 动手前先读：`memory/memory_compact.md` → `memory/rules.md` → `memory/memory.md`；方法层见 `skills/REGISTRY.md`。
> 全部可复制命令见 [`CMDS.md`](CMDS.md)（本文件只做索引，不重复命令）。

## 0. 工程定位与边界

- 本工程是一个**独立、从零建起**的扩散模型研究工程：采样器数学（DDPM / DDIM / rectified flow）用 numpy 实现并做单元测试；SD3.5（MMDiT + rectified flow）只做落地规约与惰性 import 的入口骨架。
- **现状 = 骨架**：未训练、未推理、未评测，无权重、无数据集。全机无 torch / diffusers —— 相关模块只能 `compileall` 语法检查 + 逻辑 guard 单测。
- 只做用户当轮交代的事；**发现缺口只记录 + 上报**，不得自行开工。

## 1. 目录约定

| 路径 | 是什么 | 允许的操作 |
|:--|:--|:--|
| `src/diffusion_lab/` | 源码：`schedules.py` / `ddpm.py` / `ddim.py` / `flow.py` / `sd35.py` / `models/` / `utils/` | ✅ 编辑（依赖分层见 §2） |
| `tests/` | stdlib unittest（无 numpy 也能跑的部分）+ numpy 数学测试 | ✅ 编辑 |
| `scripts/` | `check_env.py` / `plan_run.py` / `sample_sd35.py` / `verify_project.py` | ✅ 编辑 |
| `docs/` | 三份口径文档（00 总览 / 01 采样器数学 / 02 SD3.5 落地须知） | ✅ 编辑 |
| `memory/` | 活记忆：`memory.md` / `memory_compact.md` / `rules.md` / `tools/memory_lint.py` / `archive/` | ✅ 编辑（**事实进 memory**） |
| `skills/` | 工程专用 skill 的**唯一编辑源**（3 个 skill + `REGISTRY.md` + `install_project_skills.sh`） | ✅ 编辑（**方法进 skill**） |
| `.codex/skills/` | skill 的 repo 级**部署副本**（gitignore，不手改） | ⛔ 禁止直接编辑，只能由 `skills/install_project_skills.sh` 写入 |
| `runs/` `outputs/` `weights/` `logs/` | 运行产物、权重、日志 | ⛔ 不进 git（.gitignore 已挡） |

## 2. 依赖分层（硬约定）

| 层 | 模块 | 依赖 | 约定 |
|:--|:--|:--|:--|
| L0 数学/调度 | `schedules.py` | **纯 stdlib** | 不许 import numpy/torch；无 numpy 的 `test_schedules.py` 也能跑 |
| L1 采样张量运算 | `ddpm.py` / `ddim.py` / `flow.py` | **numpy** | 顶层可 import numpy；缺 numpy 的测试 `skipUnless` |
| L2 模型 / SD3.5 | `models/toy_unet.py` / `sd35.py` | **惰性 import torch + diffusers** | 模块 import 时不得 import torch；`build_pipeline(local_path)` 先校验本地路径再 import |
| L3 工具 | `scripts/*.py` | stdlib（`check_env.py` 不 import numpy/torch） | `--dry-run` 只打印，不训练不推理 |

- `src/diffusion_lab/__init__.py` 必须保持轻量：**import 时不拉 numpy/torch**。
- 任何 SD3.5 超参（`shift`、sigma 调度、分辨率桶、文本编码器组合、训练步数）**只能从本地 config 读，禁止硬编码**。

## 3. 工程铁律（动手前必读；正文在 `memory/rules.md`）

1. **任务边界**：禁止未授权的下载 / 训练 / 推理 / 评测 / >5 min 重活（须当轮明确授权）；发现缺口只记录 + 上报。
2. **权重 / 数据集必须本地路径**，禁止联网拉取；密钥只走环境变量，⛔ 不进 argv / 日志 / 仓库。
3. **重活前先量资源**（`free -m` / `uptime` / `nproc`），线程数钉死 `OMP/MKL/OPENBLAS ≤ 4`，不得并行 >1 个重活。
4. **可复现交付**：每条结论带脚本相对路径 + 可复制完整命令 + 执行机 + 产物路径；不确定就写「不确定」。
5. **受控 A/B**：同数据 / 同区间 / 同成本 / 同种子才可比；绝不加权求和多轨判据。
6. **版本库只放「源」**：runs / outputs / weights / 日志 / 缓存一律 `.gitignore`。
7. **事实进 memory、方法进 skill**；回写触发器：结论 / 口径 / 缺陷定性 / 交付件 / 旧数字作废 / 交接 / 结构变化。
8. **子代理**：并发 ≤2、只读或轻量、非重叠文件范围、禁止再 delegate；主 agent 必须复核子代理结论。
9. **未确认事实清单**（服务器 / 板卡 / 数据集 / 权重路径 / token 变量名）用「未确认」标注 + 候选文本。
10. **不编造**：本机核实不了的一律写「未确认」并给可直接使用的候选文本，不许写死未核实数字。

## 4. 日常校验（全部命令见 CMDS.md）

- 改完代码：`~/anaconda3/bin/python -m unittest discover -s tests -v` + `~/anaconda3/bin/python -m compileall -q src tests scripts memory/tools`
- 改完 memory：`python3 memory/tools/memory_lint.py`（退出码 0）
- 改完 skill：只改 `skills/` 源 → `bash skills/install_project_skills.sh` → `bash skills/install_project_skills.sh --check`（必须全绿）
- 一键汇总：`~/anaconda3/bin/python scripts/verify_project.py`

