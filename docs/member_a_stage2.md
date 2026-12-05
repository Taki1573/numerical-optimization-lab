# 阶段 2 · 成员 A 的最速下降求解器

从阶段 1 的十维目标函数出发，沿负工作梯度方向更新坐标。迭代循环、两种差分、固定步长、Armijo 回溯及强 Wolfe 搜索均在仓库中实现，运行只需要 Python 3.10 或更高版本的标准库。成员 A 委托 Codex 编写、执行并复核了此次交付。[求解器源码](../steepest_descent.py) · [命令行入口](../run_stage2_a.py) · [双方确认的参数](../configs/experiments.json)

## 归档结果

18 组短程验收来自两个十维函数、三种步长、三种梯度的全部组合。每组在双方确认的 `primary` 起点运行 4 步，实际退出原因为迭代预算用尽。这个上限用于检查切换、迭代轨迹和计数；阶段 3 的正式性能对比使用另行记录的完整预算。

另以十维 Rastrigin 的 `secondary` 起点执行完整收敛示例。初始目标值为 66.659041，29 步后降到 $7.2178\times10^{-15}$。终点解析梯度无穷范数为 $8.7945\times10^{-7}$，满足 $10^{-6}$ 阈值。运行共调用目标 262 次、工作梯度 30 次，并另做 1 次终点解析梯度复核。19 条运行记录共包含 101 个接受步和 120 个轨迹点（含 19 个起点）。

下表中的误差为固定步长第一步实际使用的梯度与解析参考值之差的无穷范数。工作梯度由已归档的更新量 $(x_0-x_1)/\alpha$ 还原。数值只描述各自主起点。

| 十维函数 | 中心差分误差 | 前向差分误差 |
|---|---:|---:|
| Rosenbrock | $7.28\times10^{-8}$ | 9.4501 |
| Rastrigin | $6.51\times10^{-8}$ | 2.2679 |

## 运行一个例子

在仓库根目录运行以下命令。例子从 Rastrigin 的十维 `secondary` 起点出发，使用强 Wolfe 步长和解析梯度。输出目录存放这次运行的 CSV 和逐步轨迹。

```sh
python3 -B run_stage2_a.py --function rastrigin --start secondary \
  --gradient-mode analytic --step-mode strong_wolfe \
  --output-dir /tmp/stage2-a-example
```

| 选项 | 可用值 | 对应含义 |
|---|---|---|
| `--function` | `rosenbrock`、`rastrigin` | 选择阶段 1 中验证过的函数和解析梯度 |
| `--start` | `primary`、`secondary` | 从共享配置读取该函数的十维起点 |
| `--gradient-mode` | `analytic`、`high`、`low` | 解析梯度、中心差分、前向差分 |
| `--step-mode` | `fixed`、`armijo`、`strong_wolfe` | 定值步长、Armijo 回溯、强 Wolfe 搜索 |
| `--max-iterations`、`--max-objective-calls` | 整数 | 对本次运行覆盖相应预算，实际采用的参数写入 CSV |

成员 B 后续做四算法对比时，可直接从 Python 调用同一个求解器。下面的代码对十维 Rosenbrock 运行一次四步接口检查；省略覆盖预算的那一行即可使用共同配置的完整上限。

```python
import json
from pathlib import Path
from benchmarks import rosenbrock, rosenbrock_grad
from steepest_descent import solver_settings, steepest_descent

config = json.loads(Path("configs/experiments.json").read_text(encoding="utf-8"))
settings = solver_settings(config, "rosenbrock")
settings["max_iterations"] = 4
result = steepest_descent(
    rosenbrock, rosenbrock_grad, config["initial_points"]["rosenbrock"]["primary"],
    gradient_mode="analytic", step_mode="strong_wolfe", settings=settings,
)
print(result["f_final"], result["nfev"], result["stop_reason"])
```

## 一步如何计算

记当前工作梯度为 $g_k$，搜索方向为 $p_k=-g_k$，接受步长后更新 $x_{k+1}=x_k+\alpha_k p_k$。

- **梯度。** 解析模式直接复用阶段 1 的梯度。中心差分逐坐标用 $[f(x+h_i e_i)-f(x-h_i e_i)]/(2h_i)$，$h_i=10^{-5}\max(1,|x_i|)$。前向差分用 $[f(x+h_i e_i)-f(x)]/h_i$，$h_i=10^{-2}\max(1,|x_i|)$，并复用当前函数值。在十维点上，一次完整中心差分需要 20 次目标调用，前向差分新增 10 次。
- **定值步长。** Rosenbrock 使用 0.0005，Rastrigin 使用 0.001。每次按该步长更新。
- **Armijo 回溯。** 从 $\alpha=1$ 开始试探，每次折半，直到 $f(x+\alpha p)\le f(x)+c_1\alpha g_k^\top p$，其中 $c_1=10^{-4}$。
- **强 Wolfe 搜索。** 除充分下降外，还要求 $|g(x+\alpha p)^\top p|\le c_2 |g_k^\top p|$，其中 $c_2=0.9$。搜索沿当前方向确定候选区间，再在区间内缩小范围。两处斜率均取本次选择的工作梯度；数值梯度模式的曲率检验使用相应的近似斜率。[强 Wolfe 条件与参数说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.line_search.html)

## 停止与计数

工作梯度的无穷范数不超过 $10^{-6}$ 时，求解器报告自身收敛。每次运行再用阶段 1 的解析梯度独立复核终点。CSV 中 `native_success` 为求解器自己的判定，`grad_inf_final` 和 `stationary_postcheck` 记录解析梯度复核。对前向差分等近似梯度，两项判定可以不同。非凸问题的驻点还需结合目标值解释。

`nit` 只计已接受的更新。`nfev` 包括初值、线搜索试点和数值差分内部的每次实际目标调用。`ngev` 计求解过程完成的工作梯度次数，Hessian 调用数为零。独立的终点复核另记在 JSON 的 `postcheck_ngev`。触及预算或搜索失败时，记录退出原因和最后一个已完成的迭代点。由此可将失败记录与成功运行放入同一张表。[共享 CSV](../results/stage2-a/runs.csv) · [各次迭代坐标、步长与函数值](../results/stage2-a/trajectories.json)

## 复核

```sh
python3 -B -m unittest discover -s tests -v
python3 -B verify_stage2_archive.py
python3 -B run_stage2_a.py --verify --output-dir /tmp/stage2-a-review
python3 -B verify_stage2_archive.py /tmp/stage2-a-review
```

按[仓库协作规范](../AGENTS.md)，前两条命令构成最小验收集合。单元测试用可手算的二次函数检查三种步长、解析与差分梯度，以及预算耗尽时的调用次数和最后一个完整迭代点。[算法测试](../tests/test_steepest_descent.py)

轨迹核验直接调用 `benchmarks.py` 中的目标函数与解析梯度。数值梯度复用求解器的差分实现，逐步检查坐标更新、目标值及所选步长应满足的条件。CSV 中的 `nit` 是一次运行的接受步总数，JSON 轨迹中的 `iteration` 是从初始点 0 开始的序号。[归档核验代码](../verify_stage2_archive.py)

最后两条命令将验收算例重新写入指定目录，再校验新结果。请给单次示例指定单独的输出目录，运行入口会覆盖该目录中的 `runs.csv` 和 `trajectories.json`。入口测试覆盖一次算例及其 CSV、JSON 的写入和读取。[运行入口测试](../tests/test_stage2_runner.py)
