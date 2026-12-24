# CMDS.md — diffusion-lab 全部可复制命令

> **唯一命令索引**。cwd 一律 = 本目录（`/run/media/manu/3061aec8-10bf-45ee-abd2-03ec85b7f084/workspace/diffusion-lab`）。
> 验收统一用 `~/anaconda3/bin/python`（3.14.6：numpy 2.4.6 + pytest 9.0.3，无 torch）。

```bash
cd /run/media/manu/3061aec8-10bf-45ee-abd2-03ec85b7f084/workspace/diffusion-lab
```

## 1. 环境自检

```bash
~/anaconda3/bin/python scripts/check_env.py
```

打印 python / numpy / torch / diffusers 可用性与 OMP/MKL/OPENBLAS 线程环境变量（纯 stdlib，不 import 重包）。

## 2. 单元测试

```bash
~/anaconda3/bin/python -m unittest discover -s tests -v      # 42 tests, OK（有 numpy：全跑）
/usr/bin/python3 -m unittest discover -s tests -v            # 无 numpy：OK (skipped=19)
```

- `tests/test_schedules.py`：纯 stdlib（无 numpy 也全跑）
- `tests/test_ddpm_ddim.py` / `tests/test_flow.py`：numpy（缺 numpy → skipUnless）
- `tests/test_sd35_guard.py`：纯 stdlib（guard 在 import torch 前生效）

## 3. 语法检查

```bash
~/anaconda3/bin/python -m compileall -q src tests scripts memory/tools
```

## 4. 一键验收

```bash
~/anaconda3/bin/python scripts/verify_project.py
```

汇总：unittest + compileall + memory_lint + skills --check，逐项 PASS/FAIL，全过 exit 0。

## 5. memory / skill

```bash
python3 memory/tools/memory_lint.py                 # 退出码 0 = 全绿
bash skills/install_project_skills.sh                # 部署 3 个 skill → .codex/skills + ~/.codex/skills
bash skills/install_project_skills.sh --check        # 只比对不改；全绿 exit 0
```

## 6. 只打印的计划 / SD3.5 dry-run

```bash
~/anaconda3/bin/python scripts/plan_run.py --stage all
~/anaconda3/bin/python scripts/sample_sd35.py --dry-run --local-path <本地权重目录>
```

- 两者都**只打印，不训练、不推理**。
- `sample_sd35.py` 默认 `--dry-run`；缺本地权重 ⇒ 非 0 退出。`--run` 未实现（需用户当轮授权）。
- 本地权重路径也可用环境变量 `DIFFUSION_SD35_WEIGHTS`（候选文本，未确认）。

## 7. 状态

```bash
git status --porcelain | head -40     # 只有未跟踪文件；无 commit（未提交）
ls -A ~/.codex/skills | wc -l         # 23（.system + 19 原有 + 3 新增）
```

## 8. 改完必跑（按改动类型）

| 改了什么 | 必跑 |
|:--|:--|
| 代码 / 测试 | `~/anaconda3/bin/python -m unittest discover -s tests -v` + `compileall` |
| memory | `python3 memory/tools/memory_lint.py` |
| skill 源 `skills/` | `bash skills/install_project_skills.sh` → `bash skills/install_project_skills.sh --check` |
| 全部 | `~/anaconda3/bin/python scripts/verify_project.py` |
