# 成员 A · 阶段 3 最终驻点结果

**18/18 个最终点通过驻点复核**。十维 Rosenbrock 与 Rastrigin 各通过 9 组。以各组正式实验的终点为起点，统一用解析梯度和强 Wolfe 线搜索求解，最终最大的解析梯度无穷范数为 $9.967706374723\times10^{-7}$，低于共同阈值 $10^{-6}$。[逐组终点、调用次数和退出原因](../results/stage3-a/refined/runs.csv)

| 函数 | 达标终点 | 最大解析梯度无穷范数 | 接受步数 | 目标函数调用次数 | 工作梯度调用次数 |
|---|---:|---:|---:|---:|---:|
| Rosenbrock | 9/9 | 9.9677064e-7 | 113,338 | 1,215,226 | 118,871 |
| Rastrigin | 9/9 | 8.1109877e-7 | 71 | 648 | 80 |
| 合计 | **18/18** | **9.9677064e-7** | **113,409** | **1,215,874** | **118,951** |

## 起点与计数口径

每个函数的 9 个起点分别取自三种步长与三种梯度组合的正式记录。最终结果表的 `start_id` 对应正式记录的 `case_id`，起点坐标取该行的 `x_final`。其中 6 组在该点已达到阈值，12 组继续迭代达到同一阈值。[校准记录](../results/stage3-a/calibration.csv) · [正式实验与原始计数](member_a_stage3.md)

上表的调用次数从各组正式终点开始计量。每组预算上限为 40,000 个接受步和 600,000 次目标调用，18 组均以 `working_gradient_tolerance` 退出。求解器另对每个最终点调用一次解析梯度，共 18 次，独立于表中的工作梯度计数。这里的判据衡量一阶驻点性。

## 复算

从仓库根目录运行下列命令。第一条核验已归档的最终点，后两条从相同起点重新计算并核验结果。

```sh
python -B run_stage3_polish_a.py --check
python -B run_stage3_polish_a.py --output-dir /tmp/stage3-a-refined
python -B run_stage3_polish_a.py --check --output-dir /tmp/stage3-a-refined
```

[最终驻点计算脚本](../run_stage3_polish_a.py) · [共同配置](../configs/experiments.json)
