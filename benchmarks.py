"""无约束测试函数及其解析梯度与 Hessian 矩阵（式 (1.1) 与式 (1.2)）。"""
from collections.abc import Iterable
from math import cos, fsum, pi, sin


def _vector(x: Iterable[float]) -> tuple[float, ...]:
    """将输入向量复制为浮点元组，避免原地修改调用方数据；约定输入为有限实数。"""
    return tuple(float(value) for value in x)


def rosenbrock(x: Iterable[float]) -> float:
    """计算 n 维 Rosenbrock 函数值 f_R(x)，对应式 (1.1)。"""
    values = _vector(x)
    return fsum(
        100 * (right - left**2) ** 2 + (1 - left) ** 2
        for left, right in zip(values, values[1:])
    )


def rosenbrock_grad(x: Iterable[float]) -> list[float]:
    """计算 Rosenbrock 函数的解析梯度 ∇f_R(x)。"""
    values = _vector(x)
    gradient = [0.0] * len(values)
    # 第 i 项仅耦合相邻变量 (x_i, x_{i+1})，内部坐标需累加左右两项贡献
    for i, (left, right) in enumerate(zip(values, values[1:])):
        residual = right - left**2
        gradient[i] += -400 * left * residual + 2 * (left - 1)
        gradient[i + 1] += 200 * residual
    return gradient


def rosenbrock_hess(x: Iterable[float]) -> list[list[float]]:
    """计算 Rosenbrock 函数的实对称三对角解析 Hessian 矩阵 H_R(x)。"""
    values = _vector(x)
    n = len(values)
    H = [[0.0] * n for _ in range(n)]
    for i, (left, right) in enumerate(zip(values, values[1:])):
        residual = right - left**2
        # 将第 i 个求和项的 2x2 局部 Hessian 子块叠加到主/次对角位置
        H[i][i] += 800 * left**2 - 400 * residual + 2
        H[i + 1][i + 1] += 200
        H[i][i + 1] -= 400 * left
        H[i + 1][i] -= 400 * left
    return H


def rastrigin(x: Iterable[float]) -> float:
    """计算 n 维 Rastrigin 函数值 f_A(x)，对应式 (1.2)。"""
    values = _vector(x)
    # 利用 10(1 - cos(2*pi*x)) = 20*sin^2(pi*x)，避免原点附近相近数相减
    return fsum(value**2 + 20 * sin(pi * value) ** 2 for value in values)


def rastrigin_grad(x: Iterable[float]) -> list[float]:
    """计算 Rastrigin 函数的解析梯度 ∇f_A(x)（各坐标可分）。"""
    values = _vector(x)
    return [2 * value + 20 * pi * sin(2 * pi * value) for value in values]


def rastrigin_hess(x: Iterable[float]) -> list[list[float]]:
    """计算 Rastrigin 函数的对角解析 Hessian 矩阵 H_A(x)。"""
    values = _vector(x)
    n = len(values)
    H = [[0.0] * n for _ in range(n)]
    for i, value in enumerate(values):
        # 目标函数按坐标完全可分，所有混合二阶偏导恒为零
        H[i][i] = 2 + 40 * pi**2 * cos(2 * pi * value)
    return H
