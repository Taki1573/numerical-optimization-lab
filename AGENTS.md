# AGENTS.md — 数值最优化课程作业编码与协作规范

> 本文件用于约束 Codex / ChatGPT 等 AI 助手在本仓库中生成和修改代码。开始写代码前请先通读本规范。

## 1. 项目定位

这是一个**本科/研究生课程小组作业**（无约束最速下降、SciPy 对比实验与二维约束 SLSQP），**不是**对外发布的生产级数值库。核心代码将直接附在课程报告中供审阅与理解，**可读性、简洁性和数学对应关系**高于工程完备度。

## 2. 禁止过度防御（重要）

除非明确要求，**一律不得**编写以下防御性代码；相关前置条件统一用 **1–2 行中文批注** 说明即可：

1. **禁止参数全量校验函数**：不要写类似 `_validate()` 去逐项校验 `configs/experiments.json` 中已固定的枚举、整数类型、`0 < c1 < c2 < 1` 或非负预算。
2. **禁止高频路径的 `isfinite` / 溢出恢复状态机**：
   - Rosenbrock 与 Rastrigin 在实数域上全局光滑有限。
   - 不要在 `benchmarks.py`、`constrained_model.py` 每次调用中做逐元素 `isfinite` 校验。
   - 不要在 `steepest_descent.py` 中构造 `_Nonfinite`、`_Search` 状态机或在每个加减乘除处嵌套 `_finite(...)` 与 `no_progress` 判停。
3. **禁止本机脚本的“生产级文件/并发防护”**：
   - 不要写目录锁防并发写（如 `.publishing`）、符号链接判断、临时备份回滚（`publish_pair`）。
   - 不要在写完 CSV/JSON 后立刻全量回读逐字段比对。
   - 不要二次以 `"rb"` 打开 CSV 检查末尾换行符、剥离 BOM 或兼容早已废弃的旧表头。
4. **允许保留的合理边界**：
   - 算法预算上限（`max_iterations`、`max_objective_calls`）和线搜索最大尝试次数（防无解函数死循环）。
   - `experiment_records.append_record` 对未定义列名的单行检查（防止拼错字段名导致数据静默丢失）。

## 3. 单一事实来源（禁止重复实现）

仓库内已有公共模块必须直接复用，**禁止在运行脚本或验证脚本中重抄公式或另起字段名**：

| 职责 | 唯一来源 | 禁止行为 |
|---|---|---|
| 目标函数与解析梯度 | `benchmarks.py` | 在验证脚本或求解脚本中重新手写 Rosenbrock / Rastrigin 公式 |
| 式 (1.3) 约束与违反量 | `constrained_model.py` | 在 `run_slsqp.py` 或验证脚本中重写 `max_violation` / 约束表达式 |
| 实验参数与共享结果字段 | `configs/experiments.json` + `experiment_records.py` | 自造别名（如 `iteration`/`fun_count`/`njev`/`equality_residue`）；约束四列直接解包 `constraint_fields(x_final)` |

## 4. 测试编写规范

- 单元测试只覆盖**数学公式正确性、算法核心分支（定值/Armijo/强 Wolfe、解析/差分梯度）、预算计数与正常 CSV/JSON 往返**。
- **禁止**为过度防御编写专门测试（如喂入 `NaN`/`Inf`/`OverflowError` 测缩步恢复、模拟文件替换失败回滚、测无尾换行 CSV 追加）。
- 任何代码改动完成后，运行以下最小验收集合即可：
  ```sh
  python -B -m unittest discover -s tests -v
  python -B verify_stage2_archive.py
  ```

## 5. 注释与可读性要求

- 报告要求“附上自编程序代码，给出关键注释”：请把注释留在**数学步骤、公式阶数（如中心差分 $O(h^2)$ / 前向差分 $O(h)$）、Armijo 与强 Wolfe 判定条件、计数口径和前置约定**上。
- 单个运行脚本尽量控制在 100 行以内，核心求解器控制在 200 行以内；如非必要，不要为了单次调用抽象多层包装类。
