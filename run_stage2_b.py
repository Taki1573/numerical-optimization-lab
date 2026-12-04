import json
from pathlib import Path
from scipy.optimize import minimize
from benchmarks import rosenbrock, rosenbrock_grad

#BFGS求解器
def solve_bfgs(fun, grad, x0, options):
    return minimize(
        fun, x0, method = "BFGS", jac = grad, options = options,
    )

#Nelder-Mead求解器
def solve_nelder_mead(fun, x0, options):
    return minimize(
        fun, x0, method = "Nelder-Mead", options = options,
    )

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
    print("success =", result.success)
    print("f_final =", result.fun)
    print("grad_inf =", max(map(abs, rosenbrock_grad(result.x))))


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
    print(result.success)

    grad_inf = max(map(abs, rosenbrock_grad(result.x)))
    threshold = convergence["common_postcheck_analytic_gradient_inf_norm"]
    stationary_postcheck = grad_inf <= threshold
    return result, grad_inf, stationary_postcheck

def main():
    config = json.loads(Path("configs/experiments.json").read_text(encoding="utf-8"))
    primary = config["initial_points"]["rosenbrock"]["primary"]

    run_bfgs_case(config, primary.copy())
    run_nelder_mead_case(config, primary.copy())


if __name__ == "__main__":
    main()