# 数值最优化课程作业

A 提供十维 Rosenbrock、Rastrigin 及其解析梯度。B 提交了式（1.3）的二维约束模型。两者共用 Rosenbrock 实现，正式实验共用一份结果表。2026 年 11 月 30 日，成员 A 转达双方已明确确认仓库现有的实验配置。

[查看阶段一联合验收记录](docs/member_b_stage1.md) · [下载空白结果表](results/experiment-template.csv) · [查看共同配置](configs/experiments.json)

## 阶段二 · 成员 A 的最速下降求解器

[求解器使用与验收](docs/member_a_stage2.md) · [自编算法](steepest_descent.py) · [运行记录](results/stage2-a/runs.csv) · [逐步轨迹](results/stage2-a/trajectories.json)

从仓库根目录执行下列命令。第一条校验仓库内的运行记录与轨迹，第二条在指定目录重新运行 18 组短程验收和 1 个收敛示例。

```sh
python3 -B verify_stage2_archive.py
python3 -B run_stage2_a.py --verify --output-dir /tmp/stage2-a-review
```

## 阶段一 · 从仓库根目录复跑

使用 Python 3.10 或更新版本。第一阶段只用 Python 标准库，已在 Python 3.13.3 上验证。

```sh
python3 -B -m unittest discover -s tests -v
python3 -B verify_stage1.py
python3 -B verify_member_b_stage1.py
```

第一条命令运行仓库中所有单元测试。后两条命令分别生成 [A 的极小点与方向导数结果](results/stage1-verification.json) 和 [B 的模型与 A/B 交接结果](results/member-b-stage1-verification.json)。两份验证脚本都支持 `--output 文件名`，核对失败时返回非零退出码。

## 函数和解析梯度

实现位于 [benchmarks.py](benchmarks.py)。四个函数接受一维实数序列，返回标量函数值或与输入等长的梯度列表。以数学下标 $i=1,\ldots,n$ 表示坐标。

**Rosenbrock** 定义为

$$
f(x)=\sum_{i=1}^{n-1}\bigl[100(x_{i+1}-x_i^2)^2+(1-x_i)^2\bigr].
$$

令 $r_i=x_{i+1}-x_i^2$。第 $i$ 个求和项对第 $i$ 个梯度分量贡献 $-400x_i r_i+2(x_i-1)$，对第 $i+1$ 个分量贡献 $200r_i$。程序按相邻变量对累加，所以中间坐标包含两项，首尾坐标分别只有一项。全 1 向量使所有平方项取零，得到全局最小值 0。

**Rastrigin** 定义为

$$
f(x)=10n+\sum_{i=1}^n [x_i^2-10\cos(2\pi x_i)],\qquad
(\nabla f(x))_i=2x_i+20\pi\sin(2\pi x_i).
$$

程序用恒等式 $1-\cos(2t)=2\sin^2(t)$ 计算与原式等价的非负求和式，减少零点附近的相消。零向量使所有项取零，得到全局最小值 0。

## 验证结果

在两组正式候选初始点及一组非对称点上，逐一检查 10 个坐标方向和 2 个混合单位方向。对每个方向 $v$，比较解析值 $a=\nabla f(x)^\top v$ 和中心差分 $b=[f(x+hv)-f(x-hv)]/(2h)$。固定 $h=10^{-5}$，通过条件为 $|a-b|\leq 2\times10^{-7}+2\times10^{-7}\max(|a|,|b|)$。另行检查两个已知极小点，以避免只在零梯度处检查导数。

| 测试函数 | 已知极小点的函数值 / 梯度无穷范数 | 非驻点的方向核对 | 最大方向导数绝对误差 |
|---|---|---:|---:|
| Rosenbrock | 0 / 0 | 36 / 36 通过 | 6.96 × 10⁻⁸ |
| Rastrigin | 0 / 0 | 36 / 36 通过 | 4.15 × 10⁻⁸ |

每条记录含实际测试点、方向向量、解析值、差分值、绝对误差与该项误差限。验证在指定点抽样进行。函数公式及其推导见上文，复跑逻辑见 [verify_stage1.py](verify_stage1.py)。

## 交接与署名

[实验配置](configs/experiments.json) 包含共同初始点、预算、停止条件及结果字段。[交接说明](HANDOFF.md) 给出导入示例、计数口径及配置确认记录。

成员 A 的函数、测试和配置由 Codex 协助编写并运行。成员 B 的原始提交包含约束模型、测试及起点数值记录。成员 A 请求 Codex 复核两者的衔接，补齐结果表、违反量计算和自动验证。各项变更可从 Git 历史追溯。

## 与协作台同步

[迭代间协作台](https://optima-duo-studio-26.neatspruce33.chatgpt.site) 打开期间会定期读取本公开仓库的 `main` 分支。“GitHub 成果库”中的短提交编号可打开对应版本。任务卡里的验收链接固定到当次验证的结果，方便日后复核。两位成员在协作台维护任务分工和打卡状态。

推送到 `main` 后，GitHub Actions 会在独立环境中执行单元测试、阶段一复核、阶段二归档核验与重跑。可在[自动验证记录](https://github.com/Taki1573/numerical-optimization-lab/actions/workflows/verify-stage-1.yml)中查看每次运行。
