# diffusion-lab · 启动摘要（memory_compact）

更新：2026-12-24 ｜ 阅读顺序：memory_compact -> rules -> memory

## 现状
- diffusion-lab：DDPM / DDIM / SD3.5 方向的独立扩散模型研究工程，2026-12-24 建仓。
- 已有骨架：src/diffusion_lab/（schedules / ddpm / ddim / flow）、models/toy_unet.py、sd35.py、scripts/、tests/、docs/、memory/、skills/。
- 全机无 torch：models/ 与 sd35.py 只做 compileall 语法检查 + 逻辑 guard 单测；未训练、未推理、未评测。
- 验收统一用 ~/anaconda3/bin/python。

## 关键决策（依赖分层）
- schedules.py：纯 stdlib。
- ddpm.py / ddim.py / flow.py：numpy。
- models/toy_unet.py / sd35.py：torch + diffusers 惰性 import（import 时不拉 torch）。
- 权重 / 数据集必须本地路径，禁止联网拉取。

## 已核实环境（2026-12-24）
- workspace 根不是 git repo，每个子目录是独立 repo
- /usr/bin/python3 = 3.14.4，无 numpy / torch / diffusers / pytest
- ~/anaconda3/bin/python = 3.14.6，有 numpy 2.4.6 + pytest 9.0.3，无 torch
- ~/anaconda3/envs/uav/bin/python = 3.12.16，有 numpy 2.5.5，无 torch / pytest

## 缺口（未确认，待用户提供）
- 服务器地址、GPU 板卡、数据集路径、SD3.5 权重路径、HF token 变量名、具体超参、项目名
  → 见 memory/memory.md 的「未确认（待用户提供）」候选文本。

## 下一步
1. 读 memory/rules.md → memory/memory.md
2. ~/anaconda3/bin/python scripts/verify_project.py 一键验收
3. 等用户确认未确认事实后再开训练 / 推理

