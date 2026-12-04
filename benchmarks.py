"""数值最优化课程的两个测试函数。输入为有限实数向量，梯度为同长度列表。"""
from collections.abc import Iterable
from math import fsum, pi, sin, cos

def _vector(x: Iterable[float]) -> tuple[float, ...]:
    """复制为浮点元组，避免修改调用方传入的向量；约定输入维度合法且全为有限实数。"""
    return tuple(float(value) for value in x)


def rosenbrock(x: Iterable[float]) -> float:
    values = _vector(x)
    return fsum(
        100 * (right - left**2) ** 2 + (1 - left) ** 2
        for left, right in zip(values, values[1:])
    )


def rosenbrock_grad(x: Iterable[float]) -> list[float]:
    values = _vector(x)
    gradient = [0.0] * len(values)
    # 每个相邻项各影响两个坐标；内部坐标会同时收到左右两项的贡献。
    for i, (left, right) in enumerate(zip(values, values[1:])):
        residual = right - left**2
        gradient[i] += -400 * left * residual + 2 * (left - 1)
        gradient[i + 1] += 200 * residual
    return gradient

def rosenbrock_hess(x):
    values = _vector(x)
    n = len(values)
    H = [[0.0] * n for _ in range(n)]
    for i, (left, right) in enumerate(zip(values, values[1:])):
        residual = right - left ** 2
        H[i][i] += 800 * left ** 2 - 400 * residual + 2
        H[i+1][i+1] += 200
        H[i][i+1] -= 400 * left
        H[i+1][i] -= 400 * left
    return H

def rastrigin(x: Iterable[float]) -> float:
    values = _vector(x)
    # 10(1 − cos(2πx)) = 20 sin²(πx)，在零点附近避免相近数相减。
    return fsum(value ** 2 + 20 * sin(pi * value) ** 2 for value in values)


def rastrigin_grad(x: Iterable[float]) -> list[float]:
    values = _vector(x)
    return [2 * value + 20 * pi * sin(2 * pi * value) for value in values]

def rastrigin_hess(x):
    values = _vector(x)
    n = len(values)
    H = [[0.0] * n for _ in range(n)]
    for i, value in enumerate(values):
        H[i][i] = 2 + 40 * pi**2 * cos(2 * pi * value)
    return H