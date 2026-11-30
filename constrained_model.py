"""式 (1.3) 的二维约束 Rosenbrock 模型。松弛量非负表示满足该约束。"""

from math import isfinite

from benchmarks import rosenbrock


BOUNDS = ((0.0, 1.0), (-0.5, 2.0))


def _point(x):
    """只接收两个有限实数，同时支持只能读取一次的迭代器。"""
    x_0, x_1 = x
    if not all(isfinite(value) for value in (x_0, x_1)):
        raise ValueError("式 (1.3) 的两个坐标都必须是有限实数")
    return float(x_0), float(x_1)


def inequalities(x):
    """按作业原顺序返回三条不等式的松弛量。"""
    x_0, x_1 = _point(x)
    return 1 - (x_0 + 2 * x_1), 1 - (x_0**2 + x_1), 1 - (x_0**2 - x_1)


def equality(x):
    """返回 2x₀ + x₁ − 1，保留符号以区分偏离方向。"""
    x_0, x_1 = _point(x)
    return 2 * x_0 + x_1 - 1


def objective(x):
    """用成员 A 的 Rosenbrock 实现计算本题的二维目标函数。"""
    return rosenbrock(_point(x))


def bound_slacks(x):
    """边界松弛量依次为 x₀ 距下界、上界，然后 x₁ 距下界、上界。"""
    x_0, x_1 = _point(x)
    (lo_0, hi_0), (lo_1, hi_1) = BOUNDS
    return x_0 - lo_0, hi_0 - x_0, x_1 - lo_1, hi_1 - x_1


def max_violation(x):
    """取等式绝对残差、三条不等式及四条边界超限量的最大值。"""
    point = _point(x)
    slacks = inequalities(point) + bound_slacks(point)
    return max(abs(equality(point)), -min(slacks))
