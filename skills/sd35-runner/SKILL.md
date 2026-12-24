---
name: sd35-runner
description: |
  diffusion-lab 的 SD3.5（MMDiT + rectified flow）落地规约：文本编码器栈、pooled/seq 嵌入、sigma shift、
  分辨率桶、LoRA/微调守卫。当用户要接 SD3.5 权重、build pipeline、跑 SD3.5 采样或微调计划时加载。
  不负责数据治理（用 diffusion-data-curator）或采样器通用门禁（用 sampler-gatekeeper）。
---

# SD3.5 Runner

> 所有具体超参（shift / sigma 调度 / 分辨率桶 / 文本编码器组合）**一律未确认，从本地 config 读**；本 skill 不写死数字。

## 什么时候用

- 要用 SD3.5 权重落地 pipeline（`build_pipeline` / `build_plan`）时。
- 要规划 SD3.5 采样、评测或 LoRA / 微调时。
- 用户提到 MMDiT、rectified flow、text encoder stack、sigma shift 时。

## 步骤

1. **权重必须本地路径**：`sd35.validate_local_path(local_path)` 先校验（绝对路径且目录存在）。远端 repo id（如 `stabilityai/stable-diffusion-3.5-large` 这类字符串）或不存在路径 ⇒ ValueError，不许回退网络。
2. **先读本地 config，再谈超参**：从本地权重目录读 `model_index.json` / `scheduler_config.json`。
3. **文本编码器栈 / pooled 与 seq 嵌入**：编码器组合、个数、维度**未确认，从本地 `model_index.json` 读**；记录每个编码器的输出是 pooled 还是 sequence，不要凭记忆写。
4. **sigma shift**：公式见 `docs/01-采样器数学口径.md` §3；数值**未确认，从本地 scheduler config 读**，禁止硬编码。
5. **分辨率桶**：**未确认，从本地 config 读**，禁止自拟数字。
6. **LoRA / 微调守卫**：adapter 权重同样必须本地路径；训练前记录 base 权重 + adapter 配置 + 种子。
7. **起 GPU 活前先量资源**：`free -m` / `uptime` / `nproc`；`OMP/MKL/OPENBLAS ≤ 4`；同时只许 1 个重活；**训练与评估不得同卡**；没有用户当轮授权不许开跑。
8. `build_pipeline(local_path)` 的顺序：**先 validate_local_path，再惰性 import torch/diffusers**（全机无 torch 时，import `diffusion_lab.sd35` 不得报错）。

## 禁止事项

- **权重必须本地路径，拒绝远端 repo id**；禁止联网拉取 / 擅自 `pip install`。
- **shift 等超参从本地 config 读，禁止硬编码**（未确认数字写「未确认」）。
- **起 GPU 活前先量资源；训练与评估不同卡**。
- 禁止无授权训练 / 推理 / 评测；禁止写死未确认的文本编码器组合、分辨率桶、训练步数。
- 禁止把实验历史写进 skill（事实进 memory）。

## 验收

- [ ] 远端 repo id / 不存在路径 ⇒ ValueError（`tests/test_sd35_guard.py`）。
- [ ] `import diffusion_lab.sd35` 在无 torch 环境下不报错（惰性 import）。
- [ ] `build_plan` / `sample_sd35.py --dry-run` 打印的 shift 等来自本地 config，不写死。
- [ ] 有资源读数（`free -m` / `uptime` / `nproc`）与线程 ≤4 的记录。
- [ ] 训练与评估不同卡（记录卡号）。

