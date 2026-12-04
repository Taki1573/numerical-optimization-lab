"""成员 B 的阶段 2 入口：使用 SciPy 的 BFGS、Nelder-Mead、trust-exact 求解并写入共用实验 CSV。"""

import json
from pathlib import Path
from scipy.optimize import minimize

from benchmarks import rosenbrock, rosenbrock_grad, rosenbrock_hess
from experiment_records import append_record


ROOT = Path(__file__).resolve().parent


# BFGS 求解器
def solve_bfgs(fun, grad, x0, options):
    return minimize(fun, x0, method="BFGS", jac=grad, options=options)


# Nelder-Mead 求解器
def solve_nelder_mead(fun, x0, options):
    return minimize(fun, x0, method="Nelder-Mead", options=options)


# trust-exact 求解器
def solve_trust_exact(fun, grad, hess, x0, options):
    return minimize(fun, x0, method="trust-exact", jac=grad, hess=hess, options=options)


def run_bfgs_case(config, x0):
    convergence = config["convergence"]
    wolfe = config["line_search"]["strong_wolfe"]
    options = {
        "gtol": convergence["bfgs_gtol"],
        "norm": float(convergence["bfgs_norm"]),
        "c1": wolfe["c1"],
        "c2": wolfe["c2"],
        "maxiter": config["budget_per_run"]["max_iterations"],
    }
    result = solve_bfgs(rosenbrock, rosenbrock_grad, x0, options)
    grad_inf = max(map(abs, rosenbrock_grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    # JSON 不允许裸 float("inf")，写入参数字典时保留原配置字符串 "inf"
    params = {**options, "norm": convergence["bfgs_norm"]}
    return result, grad_inf, stationary_postcheck, params


def run_nelder_mead_case(config, x0):
    convergence = config["convergence"]
    budget = config["budget_per_run"]
    options = {
        "xatol": convergence["nelder_mead_xatol"],
        "fatol": convergence["nelder_mead_fatol"],
        "maxiter": budget["max_iterations"],
        "maxfev": budget["max_objective_calls"],
    }
    result = solve_nelder_mead(rosenbrock, x0, options)
    grad_inf = max(map(abs, rosenbrock_grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    return result, grad_inf, stationary_postcheck, options


def run_trust_exact_case(config, x0):
    convergence = config["convergence"]
    options = {
        "gtol": convergence["trust_exact_gtol"],
        "maxiter": config["budget_per_run"]["max_iterations"],
    }
    result = solve_trust_exact(rosenbrock, rosenbrock_grad, rosenbrock_hess, x0, options)
    grad_inf = max(map(abs, rosenbrock_grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    return result, grad_inf, stationary_postcheck, options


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
