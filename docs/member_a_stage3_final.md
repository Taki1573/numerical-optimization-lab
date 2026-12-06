# 成员 A · 阶段 3 最终驻点结果

**18/18 组精修终点通过了解析梯度复核**。十维 Rosenbrock 与 Rastrigin 各有 9 组，最终最大的解析梯度无穷范数为 $9.967706374723\times10^{-7}$，满足共同阈值 $10^{-6}$。[逐组终点、调用次数和退出原因](../results/stage3-a/refined/runs.csv)

| 函数 | 达标终点 | 最大解析梯度无穷范数 | 精修接受步 | 精修目标调用 | 精修工作梯度调用 |
|---|---:|---:|---:|---:|---:|
| Rosenbrock | 9/9 | 9.9677064e-7 | 113,338 | 1,215,226 | 118,871 |
| Rastrigin | 9/9 | 8.1109877e-7 | 71 | 648 | 80 |
| 合计 | **18/18** | **9.9677064e-7** | **113,409** | **1,215,874** | **118,951** |

## 从正式实验到最终驻点

正式实验先在四个已配置的非驻点校准中心差分和前向差分，再从各函数的主起点运行三种步长与三种梯度的全部组合。精修逐组读取正式记录的 `x_final` 作起点，统一使用解析梯度、强 Wolfe 线搜索和原有最速下降求解器。6 组在精修起点即满足阈值，另外 12 组经过继续迭代达到同一阈值。[校准记录](../results/stage3-a/calibration.csv) · [正式实验与原始计数](member_a_stage3.md)

精修为每个终点单独提供最多 40,000 个接受步和 600,000 次目标调用。上表只计精修阶段的实际开销。求解器还为每组各做一次独立的解析梯度终点复核，共 18 次，单列于工作梯度计数之外。全部精修运行均以 `working_gradient_tolerance` 退出。表中的达标判据衡量一阶驻点性，Rastrigin 的不同终点可以有不同的目标值。

## 复算

从仓库根目录运行下列命令。第一条核验已归档的精修结果，后两条从正式终点重新求解并核验新结果。

```sh
python -B run_stage3_polish_a.py --check
python -B run_stage3_polish_a.py --output-dir /tmp/stage3-a-refined
python -B run_stage3_polish_a.py --check --output-dir /tmp/stage3-a-refined
```

精修 CSV 的 `start_id` 对应正式 CSV 的 `case_id`，可据此逐组追溯起点、设置与开销。[精修入口](../run_stage3_polish_a.py) · [共同配置](../configs/experiments.json)
