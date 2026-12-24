"""SciPy 无约束求解器封装（BFGS、Nelder-Mead、trust-exact）与求值预算控制。"""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import OptimizeResult, minimize

from benchmarks import rosenbrock, rosenbrock_grad, rosenbrock_hess
from experiment_records import append_record


ROOT = Path(__file__).resolve().parent


# === 1. SciPy 求解器底层接口 ===

def solve_bfgs(fun, grad, x0, options, callback=None):
    """调用 BFGS 拟牛顿法（传入目标函数与解析梯度，采用强 Wolfe 线搜索）。"""
    return minimize(
        fun, x0, method="BFGS", jac=grad, options=options, callback=callback
    )


def solve_nelder_mead(fun, x0, options):
    """调用 Nelder-Mead 单纯形法（无导数方法，仅使用目标函数值）。"""
    return minimize(fun, x0, method="Nelder-Mead", options=options)


def solve_trust_exact(fun, grad, hess, x0, options, callback=None):
    """调用 trust-exact 信赖域二阶法（传入解析梯度与解析 Hessian）。"""
    return minimize(
        fun, x0, method="trust-exact", jac=grad, hess=hess,
        options=options, callback=callback,
    )


# === 2. 目标函数求值上限拦截（用于 BFGS 与 trust-exact） ===

class ObjectiveBudgetExceeded(Exception):
    """目标函数调用次数达到预算上限时抛出的控制异常。"""


class CountedObjective:
    """包装目标函数，强制执行最大求值预算并缓存初始点函数值。"""

    def __init__(self, fun, max_objective_calls):
        self.fun = fun
        self.max_objective_calls = max_objective_calls
        self.nfev = 0
        self.initial_value = None

    def __call__(self, x):
        if self.nfev == self.max_objective_calls:
            raise ObjectiveBudgetExceeded
        self.nfev += 1
        value = self.fun(x)
        # 缓存首点函数值，防止首次回调前即耗尽预算时丢失初始目标值
        if self.nfev == 1:
            self.initial_value = value
        return value


def solve_with_budget(fun, grad, x0, options, max_objective_calls, *, hess=None):
    """在统一目标函数求值上限内运行 BFGS 或 trust-exact，并记录各阶导数计数。"""
    counted_fun = CountedObjective(fun, max_objective_calls)
    last_accepted = None
    nit = 0
    ngev = 0
    nhev = 0

    def remember(intermediate_result):
        # 每次迭代回调保存当前点；信赖域法拒绝试探步时坐标可能不变
        nonlocal last_accepted, nit
        nit += 1
        last_accepted = (intermediate_result.x.copy(), intermediate_result.fun)

    def counted_grad(x):
        nonlocal ngev
        ngev += 1
        return grad(x)

    def counted_hess(x):
        nonlocal nhev
        nhev += 1
        return hess(x)

    try:
        if hess is None:
            result = solve_bfgs(
                counted_fun, counted_grad, x0, options, callback=remember
            )
        else:
            result = solve_trust_exact(
                counted_fun, counted_grad, counted_hess, x0,
                options, callback=remember,
            )
    except ObjectiveBudgetExceeded:
        # 触及目标求值预算时，回退至最近一次回调迭代点（尚无回调则回退至起点）
        if last_accepted is None:
            final_x = np.asarray(x0)
            final_f = counted_fun.initial_value
        else:
            final_x, final_f = last_accepted
        result = OptimizeResult(
            x=final_x,
            fun=final_f,
            nit=nit,
            nfev=counted_fun.nfev,
            njev=ngev,
            nhev=nhev,
            success=False,
            message="objective_budget",
        )
    return result


# === 3. 三种求解器的参数配置与独立解析驻点复核 ===

def run_bfgs_case(config, x0, *, fun=rosenbrock, grad=rosenbrock_grad):
    """按统一配置运行 BFGS（梯度无穷范数停止 + 强 Wolfe 参数），并做独立解析复核。"""
    convergence = config["convergence"]
    wolfe = config["line_search"]["strong_wolfe"]
    options = {
        "gtol": convergence["bfgs_gtol"],
        "norm": float(convergence["bfgs_norm"]),
        "c1": wolfe["c1"],
        "c2": wolfe["c2"],
        "maxiter": config["budget_per_run"]["max_iterations"],
    }
    max_calls = config["budget_per_run"]["max_objective_calls"]
    result = solve_with_budget(fun, grad, x0, options, max_calls, hess=None)
    # 求解结束后独立计算解析梯度无穷范数，不计入求解阶段 ngev
    grad_inf = max(map(abs, grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    # JSON 不允许裸 float("inf")，写入参数字典时保留配置字符串 "inf"
    params = {**options, "norm": convergence["bfgs_norm"]}
    return result, grad_inf, stationary_postcheck, params


def run_nelder_mead_case(config, x0, *, fun=rosenbrock, grad=rosenbrock_grad):
    """运行 Nelder-Mead（单纯形坐标/函数值容差 + maxfev 预算），并独立复核解析梯度。"""
    convergence = config["convergence"]
    budget = config["budget_per_run"]
    options = {
        "xatol": convergence["nelder_mead_xatol"],
        "fatol": convergence["nelder_mead_fatol"],
        "maxiter": budget["max_iterations"],
        "maxfev": budget["max_objective_calls"],
    }
    result = solve_nelder_mead(fun, x0, options)
    # 求解过程无导数（ngev = 0），此处仅用于统一标准的事后驻点复核
    grad_inf = max(map(abs, grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    return result, grad_inf, stationary_postcheck, options


def run_trust_exact_case(
    config, x0, *, fun=rosenbrock, grad=rosenbrock_grad, hess=rosenbrock_hess
):
    """按统一配置运行 trust-exact（梯度二范数停止 + 信赖域半径参数），并独立复核。"""
    convergence = config["convergence"]
    options = {
        "gtol": convergence["trust_exact_gtol"],
        "maxiter": config["budget_per_run"]["max_iterations"],
        **config["trust_region"],
    }
    max_calls = config["budget_per_run"]["max_objective_calls"]
    result = solve_with_budget(fun, grad, x0, options, max_calls, hess=hess)
    grad_inf = max(map(abs, grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    return result, grad_inf, stationary_postcheck, options


# === 4. 实验记录组装与命令行入口 ===

def build_record(case_id, name, start_id, x0, method, gradient_mode, step_mode,
                 params, result, grad_inf, stationary_postcheck):
    return {
        "case_id": case_id,
        "function": name,
        "dimension": len(x0),
        "start_id": start_id,
        "x0": list(x0),
        "method": method,
        "gradient_mode": gradient_mode,
        "step_mode": step_mode,
        "parameters": params,
        "x_final": result.x.tolist(),
        "f_final": float(result.fun),
        "grad_inf_final": float(grad_inf),
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "ngev": int(getattr(result, "njev", 0)),
        "nhev": int(getattr(result, "nhev", 0)),
        "stop_reason": str(result.message),
        "native_success": bool(result.success),
        "stationary_postcheck": bool(stationary_postcheck),
    }


def main():
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    primary = config["initial_points"]["rosenbrock"]["primary"]

    output_csv = ROOT / "results/stage2-b/runs.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if output_csv.exists():
        output_csv.unlink()

    runs = [
        ("BFGS", "analytic", "strong_wolfe", run_bfgs_case(config, primary.copy())),
        ("Nelder-Mead", None, None, run_nelder_mead_case(config, primary.copy())),
        ("trust-exact", "analytic", None, run_trust_exact_case(config, primary.copy())),
    ]
    for method, gmode, smode, (result, grad_inf, stationary, params) in runs:
        row = build_record(
            f"stage2-b-rosenbrock-{method.lower()}", "rosenbrock", "primary",
            primary, method, gmode, smode, params, result, grad_inf, stationary,
        )
        append_record(output_csv, row)
    print(f"已保存 {len(runs)} 条记录至 {output_csv}")


if __name__ == "__main__":
    main()
