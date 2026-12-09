from benchmarks import rosenbrock_grad
from constrained_model import objective
from math import sqrt

FEASIBLE_INTERVAL = (1 / 3, sqrt(3) - 1)

def reduced_point(t):
    return t, 1.0 - 2.0 * t


def reduced_objective(t):
    return objective(reduced_point(t))


def reduced_derivative(t):
    grad_x0, grad_x1 = rosenbrock_grad(reduced_point(t))
    return grad_x0 * 1 - 2 * grad_x1

def bisect_stationary(left, right, tol=1e-12):
    """二分求解 reduced_derivative(t) = 0。"""
    while right - left > tol:
        mid = (left + right) / 2
        grad_mid = reduced_derivative(mid)
        if grad_mid < 0:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def solve_reduced():
    """比较两个端点和驻点，返回目标值最小的 t。"""
    left, right = FEASIBLE_INTERVAL
    stationary = bisect_stationary(left, right)
    candidates = (left, stationary, right)
    return min(candidates, key = reduced_objective)

if __name__ == "__main__":
    assert reduced_objective(0.5) == 6.5
    assert reduced_derivative(0.5) == 149.0
    t = solve_reduced()
    print("最优解", reduced_point(t))
    print("目标值", reduced_objective(t))
    print("一维导数", reduced_derivative(t))