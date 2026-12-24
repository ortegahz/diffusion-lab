# diffusion-lab · 记忆库使用说明（memory/README.md）

> 记忆库是**事实层**：只回答「做过什么 / 当前是什么」。
> 方法（SOP / 判据 / 规程）在 `skills/`：**事实进 memory，方法进 skill**，互不复制。

## 阅读顺序（新会话先读）

1. `memory/memory_compact.md` — 启动摘要（≤60 行：现状 / 关键决策 / 缺口 / 下一步）
2. `memory/rules.md` — 工程铁律正文（动手前必读）
3. `memory/memory.md` — 带日期的事实条目 + `## 未确认（待用户提供）` 清单
4. 需要方法 → `skills/REGISTRY.md`

## 目录

| 路径 | 是什么 | 写什么 |
|:--|:--|:--|
| `memory/memory_compact.md` | 启动摘要（≤60 行） | 现状 / 关键决策 / 缺口 / 下一步 |
| `memory/rules.md` | 工程铁律正文 | 不可协商的约束 |
| `memory/memory.md` | 事实主档 | 带 `## YYYY-MM-DD` 的日期条目 + 未确认清单 |
| `memory/archive/` | 历史归档（只增不改） | 旧的日期条目 |
| `memory/tools/memory_lint.py` | 结构检查器 | `python3 memory/tools/memory_lint.py`，退出码 0 = 全绿 |

## 怎么写（纪律）

- **只写已核实的事实**；未核实的内容一律标「未确认」并给可直接使用的候选文本，不得写成事实。
- **禁止把操作步骤写进 memory**（SOP / 命令模板 / 判据方法 → `skills/`）。
- 每条事实挂在 `## YYYY-MM-DD` 日期条目下；带来源与证据（脚本相对路径 + 可复制完整命令 + 执行机 + 产物路径）。
- 不许编造：没跑过的不能写成跑过；不确定就写「不确定」。
- `memory_compact.md` 必须保持 ≤60 行（`wc -l` 口径）。

## 回写触发器（任一发生 ⇒ 当轮回写）

- 结论变化
- 口径变化
- 缺陷定性变化
- 交付件变化
- 旧数字作废
- 交接
- 工程结构变化

没变就不写。写完跑：`python3 memory/tools/memory_lint.py` → 退出码 0。
