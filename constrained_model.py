"""式 (1.3) 二维约束 Rosenbrock 模型定义与可行性检验（松弛量非负表示满足约束）。"""
from benchmarks import rosenbrock

# 变量边界约束：0 <= x0 <= 1，-0.5 <= x1 <= 2.0
BOUNDS = ((0.0, 1.0), (-0.5, 2.0))


def _point(x):
    """解包二维坐标并转为浮点数，同时兼容单次消耗迭代器。"""
    x_0, x_1 = x
    return float(x_0), float(x_1)


def inequalities(x):
    """返回三条不等式约束的非负松弛量 c1, c2, c3（对应 SciPy ineq >= 0 约定）。"""
    x_0, x_1 = _point(x)
    return 1 - (x_0 + 2 * x_1), 1 - (x_0**2 + x_1), 1 - (x_0**2 - x_1)


def equality(x):
    """返回等式约束残差 h(x) = 2*x0 + x1 - 1，保留符号以区分偏离方向。"""
    x_0, x_1 = _point(x)
    return 2 * x_0 + x_1 - 1


def objective(x):
    """复用 benchmarks.rosenbrock 计算二维目标函数值。"""
    return rosenbrock(_point(x))


def bound_slacks(x):
    """返回四个盒边界松弛量，顺序为 x0 下/上界、x1 下/上界（非负为可行）。"""
    x_0, x_1 = _point(x)
    (lo_0, hi_0), (lo_1, hi_1) = BOUNDS
    return x_0 - lo_0, hi_0 - x_0, x_1 - lo_1, hi_1 - x_1


def max_violation(x):
    """计算最大约束违反量 V(x) = max(|h(x)|, -min_j s_j(x))；精确算术下为 0 当且仅当可行。"""
    point = _point(x)
    slacks = inequalities(point) + bound_slacks(point)
    return max(abs(equality(point)), -min(slacks))
