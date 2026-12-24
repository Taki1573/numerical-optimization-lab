"""无约束最速下降法自编求解器（含解析/差分梯度、定值/Armijo/强 Wolfe 步长）。"""

from copy import deepcopy
from math import fsum


# === 1. 实验配置与梯度计算 ===

def solver_settings(config, function):
    """深拷贝公共实验配置，确保单次求解调整预算时不污染其余算例。"""
    line = config["line_search"]
    convergence = config["convergence"]
    return deepcopy({
        **config["budget_per_run"],
        # gtol 控制迭代停止（工作梯度）；postcheck_gtol 用于终点解析复核
        "gtol": convergence["steepest_descent_working_gradient_inf_norm"],
        "postcheck_gtol": convergence["common_postcheck_analytic_gradient_inf_norm"],
        "fixed_alpha": line["fixed_alpha"][function],
        "armijo": line["armijo"],
        "strong_wolfe": line["strong_wolfe"],
        "derivative_experiment": config["derivative_experiment"],
    })


class _Stop(Exception):
    """目标求值预算耗尽或线搜索失败时提前退出，保留最后一个完整迭代点。"""


def _analytic(grad, x):
    """调用解析梯度回调，统一返回浮点元组。"""
    return tuple(float(value) for value in grad(x))


def _difference(value_at, x, f, scheme, relative_step):
    """计算有限差分数值梯度：中心差分 O(h^2) 每维 2 次求值，前向差分 O(h) 复用 f(x)。"""
    values = []
    for i, xi in enumerate(x):
        # 扰动尺度 h_i = s * max(1, |x_i|)：大坐标按比例缩放，小坐标保留下限防浮点吸收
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


# === 2. 求值预算控制与方向导数辅助 ===

class _Evaluations:
    """统计目标求值 nfev 与完整工作梯度求值 ngev，并强制执行目标调用上限。"""

    def __init__(self, fun, analytic_grad, gradient_mode, settings):
        self.fun = fun
        self.analytic_grad = analytic_grad
        self.mode = gradient_mode
        self.settings = settings
        self.nfev = 0
        self.ngev = 0

    def value(self, x):
        # nfev 逐次计入初始点、线搜索试探点与数值差分扰动点
        if self.nfev >= self.settings["max_objective_calls"]:
            raise _Stop("objective_budget")
        self.nfev += 1
        return float(self.fun(x))

    def gradient(self, x, value):
        if self.mode == "analytic":
            gradient = _analytic(self.analytic_grad, x)
        else:
            diff = self.settings["derivative_experiment"][self.mode]
            gradient = _difference(
                self.value, x, value, diff["scheme"], diff["relative_step"]
            )
        # 若差分中途触及目标求值上限，此处不会执行，未完成的梯度不计入 ngev
        self.ngev += 1
        return gradient


def _trial(x, g, alpha):
    """沿负工作梯度方向 p = -g 生成试探点 x + alpha * p = x - alpha * g。"""
    return tuple(xi - alpha * gi for xi, gi in zip(x, g))


def _slope(gradient, initial_gradient):
    """计算沿固定搜索方向 p = -g_k 的工作方向导数 s_k(alpha) = g(x + alpha*p)^T p。"""
    return -fsum(a * b for a, b in zip(gradient, initial_gradient))


# Armijo 回溯、强 Wolfe 区间确定与区间二分各自的最大试探次数上限
_LINE_ATTEMPTS = 128


# === 3. 强 Wolfe 线搜索（对应算法 1 与算法 2） ===

def _strong_wolfe(evals, x, f, g, slope0, params):
    """两阶段强 Wolfe 线搜索：先倍增确定包围区间，再二分收窄并返回步长及新梯度。"""
    c1, c2 = params["c1"], params["c2"]

    def armijo_limit(alpha):
        return f + c1 * alpha * slope0

    # 第二阶段（Zoom）：lo 为当前最优满足充分下降条件的参考端点，不要求 lo < hi
    def zoom(lo, hi, f_lo):
        for _ in range(_LINE_ATTEMPTS):
            alpha = lo + (hi - lo) * 0.5
            # 浮点精度下中点与端点重合，区间已无法继续二分
            if alpha == lo or alpha == hi:
                break
            point = _trial(x, g, alpha)
            value = evals.value(point)
            # 未满足充分下降或未严格优于参考点时，收缩 hi 且无需计算梯度
            if value > armijo_limit(alpha) or value >= f_lo:
                hi = alpha
                continue
            grad = evals.gradient(point, value)
            slope = _slope(grad, g)
            # 同时满足充分下降与强曲率条件 |s_k(alpha)| <= c2 * |s_k(0)|，接受步长
            if abs(slope) <= c2 * abs(slope0):
                return point, value, grad, alpha
            # 若 s_k(alpha) * (hi - lo) >= 0，翻转端点以保持从新 lo 朝 hi 为下降方向
            if (slope >= 0) == (hi >= lo):
                hi = lo
            lo, f_lo = alpha, value
        raise _Stop("line_search_failed")

    # 第一阶段（Bracketing）：从 alpha = 1 倍增试探，定位包含强 Wolfe 步长的区间
    previous, f_previous = 0.0, f
    alpha = 1.0
    for i in range(_LINE_ATTEMPTS):
        point = _trial(x, g, alpha)
        value = evals.value(point)
        # 违反充分下降，或非首步时函数值不再严格下降，则 [previous, alpha] 已包围解
        if value > armijo_limit(alpha) or (i and value >= f_previous):
            return zoom(previous, alpha, f_previous)
        grad = evals.gradient(point, value)
        slope = _slope(grad, g)
        if abs(slope) <= c2 * abs(slope0):
            return point, value, grad, alpha
        # 方向导数变为非负，说明已越过一维极小点，以当前点为参考端点进入二分
        if slope >= 0:
            return zoom(alpha, previous, value)
        previous, f_previous = alpha, value
        alpha *= 2.0
    raise _Stop("line_search_failed")


# === 4. 步长策略分派与主迭代循环 ===

def _step(evals, x, f, g, mode, settings):
    """按定值步长、Armijo 回溯或强 Wolfe 策略计算单步更新与新点梯度。"""
    if mode == "fixed":
        # 定值步长直接沿 -g 移动固定距离，不检验充分下降条件
        alpha = settings["fixed_alpha"]
        point = _trial(x, g, alpha)
        value = evals.value(point)
        return point, value, evals.gradient(point, value), alpha

    # 工作初始斜率 s_k(0) = -||g_k||_2^2 < 0；差分模式下真实方向导数可能为正
    slope0 = _slope(g, g)
    if mode == "strong_wolfe":
        return _strong_wolfe(evals, x, f, g, slope0, settings["strong_wolfe"])

    # Armijo 回溯：从 initial_alpha 按 shrink_factor 逐次缩步，直至满足充分下降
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
    """执行无约束最速下降法，返回终点、求值计数、解析复核结果及迭代轨迹。

    工作梯度无穷范数控制内部停止；退出后用解析梯度独立复核终点驻点性，
    复核调用次数单独记录于 postcheck_ngev，不计入求解阶段的 ngev。
    """
    x = tuple(float(value) for value in x0)
    evals = _Evaluations(fun, analytic_grad, gradient_mode, settings)
    f = None
    trajectory = [
        {"iteration": 0, "x": list(x), "f": None, "grad_inf": None, "alpha": None}
    ]
    try:
        f = evals.value(x)
        trajectory[0]["f"] = f
        g = evals.gradient(x, f)
        norm = max(map(abs, g))
        trajectory[0]["grad_inf"] = norm
        while True:
            # 优先检验工作梯度停止准则，再检验最大接受步数上限
            if norm <= settings["gtol"]:
                reason = "working_gradient_tolerance"
                break
            if len(trajectory) - 1 >= settings["max_iterations"]:
                reason = "iteration_budget"
                break
            # 仅当 _step 完整返回后才更新当前点；预算耗尽或搜索失败时保留上一个完整点
            x, f, g, alpha = _step(evals, x, f, g, step_mode, settings)
            norm = max(map(abs, g))
            trajectory.append({
                "iteration": len(trajectory), "x": list(x), "f": f,
                "grad_inf": norm, "alpha": alpha,
            })
    except _Stop as stop:
        reason = str(stop)

    # 独立解析梯度复核：统一以 ||∇f(x_end)||_inf <= postcheck_gtol 判定驻点
    grad_inf_final = None
    postcheck_ngev = int(f is not None)
    if postcheck_ngev:
        grad_inf_final = max(map(abs, _analytic(analytic_grad, x)))
    stationary = (
        None if grad_inf_final is None
        else grad_inf_final <= settings["postcheck_gtol"]
    )
    return {
        "x_final": list(x), "f_final": f, "grad_inf_final": grad_inf_final,
        "nit": len(trajectory) - 1, "nfev": evals.nfev, "ngev": evals.ngev, "nhev": 0,
        "stop_reason": reason, "native_success": reason == "working_gradient_tolerance",
        "stationary_postcheck": stationary, "postcheck_ngev": postcheck_ngev,
        "trajectory": trajectory,
    }
