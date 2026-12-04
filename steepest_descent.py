"""无约束最速下降。回调函数接受实数坐标序列；主循环、差分和步长搜索均为自编。"""

from copy import deepcopy
from math import fsum


def solver_settings(config, function):
    """取两人已确认的设置；返回的嵌套字典可以独立修改。"""
    line = config["line_search"]
    convergence = config["convergence"]
    return deepcopy({
        **config["budget_per_run"],
        "gtol": convergence["steepest_descent_working_gradient_inf_norm"],
        "postcheck_gtol": convergence["common_postcheck_analytic_gradient_inf_norm"],
        "fixed_alpha": line["fixed_alpha"][function],
        "armijo": line["armijo"],
        "strong_wolfe": line["strong_wolfe"],
        "derivative_experiment": config["derivative_experiment"],
    })


class _Stop(Exception):
    """用于预算耗尽或线搜索失败时提前退出，保留最后一个完整迭代点。"""


def _analytic(grad, x):
    # 计算解析梯度，约定返回与 x 同维的有限实数序列
    return tuple(float(value) for value in grad(x))


def _difference(value_at, x, f, scheme, relative_step):
    """计算数值梯度：中心差分 O(h^2) 每维调用 2 次目标，前向差分 O(h) 复用本点 f。"""
    # 双精度下 relative_step(1e-5/1e-2) 乘 max(1, |xi|) 不会发生 xi ± h == xi 下溢。
    values = []
    for i, xi in enumerate(x):
        h = relative_step * max(1.0, abs(xi))
        trial = list(x)
        trial[i] = xi + h
        f_plus = value_at(tuple(trial))
        if scheme == "central":
            trial[i] = xi - h
            f_minus = value_at(tuple(trial))
            component = (f_plus - f_minus) / (2 * h)
        else:
            component = (f_plus - f) / h
        values.append(component)
    return tuple(values)


class _Evaluations:
    """统一统计目标调用 nfev 与完整工作梯度调用 ngev，并强制执行目标调用预算上限。"""

    def __init__(self, fun, analytic_grad, gradient_mode, settings):
        self.fun = fun
        self.analytic_grad = analytic_grad
        self.mode = gradient_mode
        self.settings = settings
        self.nfev = 0
        self.ngev = 0

    def value(self, x):
        if self.nfev >= self.settings["max_objective_calls"]:
            raise _Stop("objective_budget")
        self.nfev += 1
        return float(self.fun(x))

    def gradient(self, x, value):
        if self.mode == "analytic":
            gradient = _analytic(self.analytic_grad, x)
        else:
            diff = self.settings["derivative_experiment"][self.mode]
            gradient = _difference(self.value, x, value, diff["scheme"], diff["relative_step"])
        self.ngev += 1
        return gradient


def _trial(x, g, alpha):
    # 计算试探点 x_{trial} = x - αg
    return tuple(xi - alpha * gi for xi, gi in zip(x, g))


def _slope(gradient, initial_gradient):
    # 搜索方向始终为 p = -initial_gradient，返回方向导数 g(x+αp)^T p
    return -fsum(a * b for a, b in zip(gradient, initial_gradient))


# 为不满足线搜索条件的函数设定有限尝试次数，避免死循环；触达预算可更早退出。
_LINE_ATTEMPTS = 128


def _strong_wolfe(evals, x, f, g, slope0, params):
    """沿 -g 先倍增包围，再二分缩小区间；返回满足强 Wolfe 条件的试探点与梯度。
    批注：课程测试函数（Rosenbrock/Rastrigin）全局光滑有限，不做非有限试探点缩步恢复。
    """
    c1, c2 = params["c1"], params["c2"]

    def armijo_limit(alpha):
        return f + c1 * alpha * slope0

    # 阶段 2（zoom）：在 [lo, hi] 内二分收窄，保持 lo 为当前最佳可行点
    def zoom(lo, hi, f_lo):
        for _ in range(_LINE_ATTEMPTS):
            alpha = lo + (hi - lo) * 0.5
            if alpha == lo or alpha == hi:
                break
            point = _trial(x, g, alpha)
            value = evals.value(point)
            if value > armijo_limit(alpha) or value >= f_lo:
                hi = alpha
                continue
            grad = evals.gradient(point, value)
            slope = _slope(grad, g)
            # 满足强 Wolfe 曲率条件 |φ'(α)| <= c2 |φ'(0)|
            if abs(slope) <= c2 * abs(slope0):
                return point, value, grad, alpha
            # 保证更新后从新 lo 朝 hi 仍为下降方向
            if (slope >= 0) == (hi >= lo):
                hi = lo
            lo, f_lo = alpha, value
        raise _Stop("line_search_failed")

    # 阶段 1（bracketing）：从 α=1 开始倍增试探，定位包含强 Wolfe 步长的区间
    previous, f_previous = 0.0, f
    alpha = 1.0
    for i in range(_LINE_ATTEMPTS):
        point = _trial(x, g, alpha)
        value = evals.value(point)
        if value > armijo_limit(alpha) or (i and value >= f_previous):
            return zoom(previous, alpha, f_previous)
        grad = evals.gradient(point, value)
        slope = _slope(grad, g)
        if abs(slope) <= c2 * abs(slope0):
            return point, value, grad, alpha
        if slope >= 0:
            return zoom(alpha, previous, value)
        previous, f_previous = alpha, value
        alpha *= 2.0
    raise _Stop("line_search_failed")


def _step(evals, x, f, g, mode, settings):
    if mode == "fixed":
        alpha = settings["fixed_alpha"]
        point = _trial(x, g, alpha)
        value = evals.value(point)
        return point, value, evals.gradient(point, value), alpha
    # 最速下降方向为 -g，外层已排除驻点，初始方向导数 slope0 = -||g||_2^2 恒为负
    slope0 = _slope(g, g)
    if mode == "strong_wolfe":
        return _strong_wolfe(evals, x, f, g, slope0, settings["strong_wolfe"])
    # Armijo 回溯：从 initial_alpha 按 shrink_factor 缩步，直至满足充分下降条件
    params = settings["armijo"]
    alpha = params["initial_alpha"]
    for _ in range(_LINE_ATTEMPTS):
        point = _trial(x, g, alpha)
        value = evals.value(point)
        if value <= f + params["c1"] * alpha * slope0:
            return point, value, evals.gradient(point, value), alpha
        alpha *= params["shrink_factor"]
    raise _Stop("line_search_failed")


def steepest_descent(fun, analytic_grad, x0, *, gradient_mode, step_mode, settings):
    """求解并返回优化计数、独立解析梯度复核和逐个已接受步的轨迹。

    工作梯度的无穷范数控制原生成功标志。nfev 包含初始评估、试探点和差分
    探针；ngev 只统计完整工作梯度。postcheck_ngev 单列解析复核尝试次数。
    """
    # 约定：起点 x0 为非空有限实数向量；gradient_mode、step_mode 与 settings 参数均由实验配置保证合法
    x = tuple(float(value) for value in x0)
    evals = _Evaluations(fun, analytic_grad, gradient_mode, settings)
    f = None
    trajectory = [{"iteration": 0, "x": list(x), "f": None, "grad_inf": None, "alpha": None}]
    try:
        f = evals.value(x)
        trajectory[0]["f"] = f
        g = evals.gradient(x, f)
        norm = max(map(abs, g))
        trajectory[0]["grad_inf"] = norm
        while True:
            if norm <= settings["gtol"]:
                reason = "working_gradient_tolerance"
                break
            if len(trajectory) - 1 >= settings["max_iterations"]:
                reason = "iteration_budget"
                break
            x, f, g, alpha = _step(evals, x, f, g, step_mode, settings)
            norm = max(map(abs, g))
            trajectory.append({
                "iteration": len(trajectory), "x": list(x), "f": f,
                "grad_inf": norm, "alpha": alpha,
            })
    except _Stop as stop:
        reason = str(stop)

    # 若已评估起点，用真实解析梯度独立复核终点驻点性
    grad_inf_final = None
    postcheck_ngev = int(f is not None)
    if postcheck_ngev:
        grad_inf_final = max(map(abs, _analytic(analytic_grad, x)))
    stationary = None if grad_inf_final is None else grad_inf_final <= settings["postcheck_gtol"]
    return {
        "x_final": list(x), "f_final": f, "grad_inf_final": grad_inf_final,
        "nit": len(trajectory) - 1, "nfev": evals.nfev, "ngev": evals.ngev, "nhev": 0,
        "stop_reason": reason, "native_success": reason == "working_gradient_tolerance",
        "stationary_postcheck": stationary, "postcheck_ngev": postcheck_ngev,
        "trajectory": trajectory,
    }
