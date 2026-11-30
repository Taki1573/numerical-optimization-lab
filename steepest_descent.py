"""无约束最速下降。回调函数接受实数坐标序列；主循环、差分和步长搜索均为自编。"""

from copy import deepcopy
from math import fsum, isfinite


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


def _validate(settings, gradient_mode, step_mode):
    if gradient_mode not in ("analytic", "high", "low"):
        raise ValueError("gradient_mode 应为 analytic、high 或 low")
    if step_mode not in ("fixed", "armijo", "strong_wolfe"):
        raise ValueError("step_mode 应为 fixed、armijo 或 strong_wolfe")
    for name in ("max_iterations", "max_objective_calls"):
        if type(settings[name]) is not int or settings[name] < 0:
            raise ValueError(f"{name} 需要非负整数")
    for name in ("gtol", "postcheck_gtol"):
        if not isfinite(settings[name]) or settings[name] < 0:
            raise ValueError(f"{name} 需要非负有限数")
    if gradient_mode != "analytic":
        diff = settings["derivative_experiment"][gradient_mode]
        if diff["scheme"] not in ("forward", "central"):
            raise ValueError("差分格式应为 forward 或 central")
        if not isfinite(diff["relative_step"]) or diff["relative_step"] <= 0:
            raise ValueError("差分相对步长必须为正的有限数")
    if step_mode == "fixed":
        if not isfinite(settings["fixed_alpha"]) or settings["fixed_alpha"] <= 0:
            raise ValueError("固定步长必须为正的有限数")
    elif step_mode == "armijo":
        params = settings["armijo"]
        if not isfinite(params["initial_alpha"]) or params["initial_alpha"] <= 0:
            raise ValueError("Armijo 初始步长必须为正的有限数")
        if not (0 < params["c1"] < 1 and 0 < params["shrink_factor"] < 1):
            raise ValueError("Armijo c1 与收缩比必须介于 0 和 1 之间")
    else:
        params = settings["strong_wolfe"]
        if not 0 < params["c1"] < params["c2"] < 1:
            raise ValueError("强 Wolfe 常数须满足 0 < c1 < c2 < 1")


class _Stop(Exception):
    """正常结束本次运行，保留已接受的完整迭代。"""


class _Nonfinite(_Stop):
    def __init__(self):
        super().__init__("nonfinite_value")


def _finite(value):
    if not isfinite(value):
        raise _Nonfinite()
    return value


def _analytic(grad, x):
    values = tuple(_finite(float(value)) for value in grad(x))
    if len(values) != len(x):
        raise ValueError("解析梯度与输入点的维数必须相同")
    return values


def _difference(value_at, x, f, scheme, relative_step):
    """前向差分复用本点 f；中心差分每个坐标调用目标两次。"""
    values = []
    for i, xi in enumerate(x):
        h = _finite(relative_step * max(1.0, abs(xi)))
        plus = _finite(xi + h)
        if plus == xi:
            raise _Stop("no_progress")
        trial = list(x)
        trial[i] = plus
        f_plus = value_at(tuple(trial))
        if scheme == "central":
            trial[i] = _finite(xi - h)
            if trial[i] == xi:
                raise _Stop("no_progress")
            f_minus = value_at(tuple(trial))
            component = (f_plus - f_minus) / _finite(2 * h)
        else:
            component = (f_plus - f) / h
        values.append(_finite(component))
    return tuple(values)


class _Evaluations:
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
        return _finite(float(self.fun(x)))

    def gradient(self, x, value):
        if self.mode == "analytic":
            gradient = _analytic(self.analytic_grad, x)
        else:
            diff = self.settings["derivative_experiment"][self.mode]
            gradient = _difference(self.value, x, value, diff["scheme"], diff["relative_step"])
        self.ngev += 1
        return gradient


def _trial(x, g, alpha):
    point = tuple(_finite(xi - alpha * gi) for xi, gi in zip(x, g))
    if point == x:
        raise _Stop("no_progress")
    return point


def _slope(gradient, initial_gradient):
    # 搜索方向始终为 -initial_gradient。
    return _finite(-fsum(_finite(a * b) for a, b in zip(gradient, initial_gradient)))


# 为不满足线搜索条件的函数设定有限的尝试次数；触达预算可以更早退出。
_LINE_ATTEMPTS = 128


class _Search:
    """试探点可超出目标的数值范围，因此两种自适应搜索都允许缩短步长。"""

    def __init__(self, evals, x, g):
        self.evals = evals
        self.x = x
        self.g = g
        self.saw_nonfinite = False
        self.saw_finite_test = False

    def probe(self, alpha):
        try:
            point = _trial(self.x, self.g, alpha)
            return point, self.evals.value(point)
        except (_Nonfinite, OverflowError, FloatingPointError):
            self.saw_nonfinite = True
            return None, None
        except _Stop as stop:
            if str(stop) == "no_progress":
                self.failed("no_progress")
            raise

    def derivative(self, point, value, *, need_slope):
        try:
            grad = self.evals.gradient(point, value)
            slope = _slope(grad, self.g) if need_slope else None
            self.saw_finite_test = True
            return grad, slope
        except (_Nonfinite, OverflowError, FloatingPointError):
            self.saw_nonfinite = True
            return None, None

    def failed(self, reason="line_search_failed"):
        if self.saw_nonfinite and not self.saw_finite_test:
            raise _Nonfinite()
        raise _Stop(reason)


def _strong_wolfe(search, f, slope0, params):
    """沿 -g 先倍增包围，再二分缩小区间；返回已核验曲率的试探梯度。"""
    c1, c2 = params["c1"], params["c2"]

    def armijo_limit(alpha):
        return f + c1 * alpha * slope0

    def zoom(lo, hi, f_lo):
        for _ in range(_LINE_ATTEMPTS):
            alpha = lo + (hi - lo) * 0.5
            if alpha == lo or alpha == hi:
                break
            point, value = search.probe(alpha)
            if point is None:
                hi = alpha
                continue
            if value > armijo_limit(alpha) or value >= f_lo:
                search.saw_finite_test = True
                hi = alpha
                continue
            grad, slope = search.derivative(point, value, need_slope=True)
            if grad is None:
                hi = alpha
                continue
            if abs(slope) <= c2 * abs(slope0):
                return point, value, grad, alpha
            if (slope >= 0) == (hi >= lo):
                hi = lo
            lo, f_lo = alpha, value
        search.failed()

    previous, f_previous = 0.0, f
    alpha = 1.0
    for i in range(_LINE_ATTEMPTS):
        point, value = search.probe(alpha)
        if point is None:
            return zoom(previous, alpha, f_previous)
        if value > armijo_limit(alpha) or (i and value >= f_previous):
            search.saw_finite_test = True
            return zoom(previous, alpha, f_previous)
        grad, slope = search.derivative(point, value, need_slope=True)
        if grad is None:
            return zoom(previous, alpha, f_previous)
        if abs(slope) <= c2 * abs(slope0):
            return point, value, grad, alpha
        if slope >= 0:
            return zoom(alpha, previous, value)
        previous, f_previous = alpha, value
        alpha *= 2.0
    search.failed()


def _step(evals, x, f, g, mode, settings):
    if mode == "fixed":
        alpha = settings["fixed_alpha"]
        point = _trial(x, g, alpha)
        value = evals.value(point)
        return point, value, evals.gradient(point, value), alpha
    slope0 = _slope(g, g)
    if slope0 >= 0:
        raise _Stop("no_progress")
    search = _Search(evals, x, g)
    if mode == "strong_wolfe":
        return _strong_wolfe(search, f, slope0, settings["strong_wolfe"])
    params = settings["armijo"]
    alpha = params["initial_alpha"]
    for _ in range(_LINE_ATTEMPTS):
        point, value = search.probe(alpha)
        if point is not None:
            if value <= f + params["c1"] * alpha * slope0:
                grad, _ = search.derivative(point, value, need_slope=False)
                if grad is not None:
                    return point, value, grad, alpha
            else:
                search.saw_finite_test = True
        alpha *= params["shrink_factor"]
    search.failed()


def steepest_descent(fun, analytic_grad, x0, *, gradient_mode, step_mode, settings):
    """求解并返回优化计数、独立解析梯度复核和逐个已接受步的轨迹。

    工作梯度的无穷范数控制原生成功标志。nfev 包含初始评估、试探点和差分
    探针；ngev 只统计完整工作梯度。postcheck_ngev 单列解析复核尝试次数。
    初始目标尚未得到时轨迹保留起点，相关指标为空。
    """
    _validate(settings, gradient_mode, step_mode)
    x = tuple(float(value) for value in x0)
    if not x or not all(isfinite(value) for value in x):
        raise ValueError("起点需要由有限实数组成的非空序列")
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
            trajectory.append({"iteration": len(trajectory), "x": list(x), "f": f,
                               "grad_inf": norm, "alpha": alpha})
    except _Stop as stop:
        reason = str(stop)
    except (OverflowError, FloatingPointError):
        reason = "nonfinite_value"

    grad_inf_final = None
    postcheck_ngev = int(f is not None)
    if postcheck_ngev:
        try:
            grad_inf_final = max(map(abs, _analytic(analytic_grad, x)))
        except (_Stop, OverflowError, FloatingPointError):
            pass
    stationary = None if grad_inf_final is None else grad_inf_final <= settings["postcheck_gtol"]
    return {
        "x_final": list(x), "f_final": f, "grad_inf_final": grad_inf_final,
        "nit": len(trajectory) - 1, "nfev": evals.nfev, "ngev": evals.ngev, "nhev": 0,
        "stop_reason": reason, "native_success": reason == "working_gradient_tolerance",
        "stationary_postcheck": stationary, "postcheck_ngev": postcheck_ngev,
        "trajectory": trajectory,
    }
