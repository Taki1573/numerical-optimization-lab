"""式 (1.3) 二维约束 Rosenbrock 问题的等式消元降维与二分法独立参考解。"""
from math import sqrt

from benchmarks import rosenbrock_grad
from constrained_model import objective

# 由等式 2*x0 + x1 = 1 消去 x1 并代入三条不等式与盒约束，得可行区间 [1/3, sqrt(3)-1]
FEASIBLE_INTERVAL = (1 / 3, sqrt(3) - 1)


def reduced_point(t):
    """由一维参数 t = x0 还原可行线段上的二维坐标 X(t) = (t, 1 - 2t)。"""
    return t, 1.0 - 2.0 * t


def reduced_objective(t):
    """计算沿可行线段的一元限制函数 g(t) = f(X(t))。"""
    return objective(reduced_point(t))


def reduced_derivative(t):
    """由链式法则计算一阶导数 g'(t) = d^T ∇f(X(t))，其中切向量 d = (1, -2)^T。"""
    grad_x0, grad_x1 = rosenbrock_grad(reduced_point(t))
    return grad_x0 - 2 * grad_x1


def bisect_stationary(left, right, tol=1e-12):
    """二分求解 g'(t) = 0；区间长度 <= tol 时返回中点，坐标误差上界 <= tol。"""
    # 在可行区间上 g''(t) >= 4006/3 > 0，故 g'(t) 严格递增且两端异号，存在唯一零点
    while right - left > tol:
        mid = (left + right) / 2
        grad_mid = reduced_derivative(mid)
        if grad_mid < 0:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def solve_reduced():
    """比较可行区间两端点与内部二分驻点，返回目标函数值最小的全局参考解 t_ref。"""
    left, right = FEASIBLE_INTERVAL
    stationary = bisect_stationary(left, right)
    candidates = (left, stationary, right)
    return min(candidates, key=reduced_objective)


if __name__ == "__main__":
    assert reduced_objective(0.5) == 6.5
    assert reduced_derivative(0.5) == 149.0
    t = solve_reduced()
    print("最优解", reduced_point(t))
    print("目标值", reduced_objective(t))
    print("一维导数", reduced_derivative(t))
