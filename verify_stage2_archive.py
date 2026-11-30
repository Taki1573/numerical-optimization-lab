"""按两个目标函数的独立闭式表达式，逐步核验阶段二归档的迭代轨迹。"""

import argparse
import json
import math
from pathlib import Path
from sys import float_info

from experiment_records import read_records


ROOT = Path(__file__).resolve().parent


def reference_value(name, x):
    if name == "rosenbrock":
        return math.fsum((1 - u)**2 + 100 * (v - u*u)**2 for u, v in zip(x, x[1:]))
    if name == "rastrigin":
        return math.fsum(t*t + 10 * (1 - math.cos(2*math.pi*t)) for t in x)
    raise ValueError(f"未知函数 {name}")


def reference_gradient(name, x, mode, differences):
    """直接算差分商的闭式值，避开求解器对两个相近函数值作差的路径。"""
    gradient = []
    for i, z in enumerate(x):
        h = differences[mode]["relative_step"] * max(1, abs(z)) if mode != "analytic" else 0
        if name == "rosenbrock":
            # 固定其他坐标，此坐标的一元截面为 a*z^4 + b*z² + c*z + 常数。
            a, b, c = (100, 1 - 200*x[i+1], -2) if i + 1 < len(x) else (0, 0, 0)
            if i > 0:
                b += 100
                c -= 200 * x[i-1]**2
            derivative = 4*a*z**3 + 2*b*z + c
            if mode == "high":
                derivative += 4*a*z*h*h
            elif mode == "low":
                derivative += (6*a*z*z + b)*h + 4*a*z*h*h + a*h**3
        else:
            angle = 2 * math.pi * z
            if mode == "analytic":
                derivative = 2*z + 20*math.pi*math.sin(angle)
            elif mode == "high":
                derivative = 2*z + 10*math.sin(angle)*math.sin(2*math.pi*h)/h
            else:
                derivative = 2*z + h + 20*math.sin(angle + math.pi*h)*math.sin(math.pi*h)/h
        gradient.append(derivative)
    return gradient


def require(condition, case, detail):
    if not condition:
        raise ValueError(f"{case}: {detail}")


def audit_steps(row, points, config):
    case, name, mode = row["case_id"], row["function"], row["gradient_mode"]
    step = row["step_mode"]
    differences, line = config["derivative_experiment"], config["line_search"]
    require(len(points) == row["nit"] + 1, case, "轨迹长度与 nit 不符")
    require(points[0]["x"] == row["x0"] and points[-1]["x"] == row["x_final"], case, "起点或终点不符")
    require(points[0]["alpha"] is None, case, "初始点步长须为空")
    previous = None
    objective_trials = 1  # 初始点本身。回溯的试探次数可从每一步的实际 alpha 独立还原。
    for index, point in enumerate(points):
        x = point["x"]
        label = f"{case}/{index}"
        require(len(x) == row["dimension"] and point["iteration"] == index, label, "维度或迭代编号不符")
        f = reference_value(name, x)
        g = reference_gradient(name, x, mode, differences)
        # 差分商的舍入误差随 |f|/h 放大。解析梯度只受常规浮点误差影响。
        scale = 1 + abs(f) + max(map(abs, g))
        relative_step = 1 if mode == "analytic" else differences[mode]["relative_step"]
        gerr = 32 * float_info.epsilon * scale / relative_step
        ferr = 32 * float_info.epsilon * (1 + abs(f) + 10 * len(x))
        require(abs(point["f"] - f) <= ferr, label, "目标值不符")
        require(abs(point["grad_inf"] - max(map(abs, g))) <= gerr, label, "工作梯度范数不符")
        if previous is not None:
            last_x, last_f, last_g, last_error = previous
            alpha = point["alpha"]
            require(math.isfinite(alpha) and alpha > 0, label, "步长须为正有限数")
            for old, new, grad in zip(last_x, x, last_g, strict=True):
                tol = alpha * last_error + 16 * float_info.epsilon * (1 + abs(new) + abs(old))
                require(abs(new - (old - alpha * grad)) <= tol, label, "更新方向或步长不符")
            if step == "fixed":
                require(alpha == line["fixed_alpha"][name], label, "定值步长不符")
                objective_trials += 1
            else:
                if step == "armijo":
                    candidate = line[step]["initial_alpha"]
                    while candidate > alpha:
                        candidate *= line[step]["shrink_factor"]
                        objective_trials += 1
                    require(candidate == alpha, label, "步长不在回溯序列上")
                    objective_trials += 1
                c1 = line[step]["c1"]
                norm2 = math.fsum(v*v for v in last_g)
                slope_error = 2 * last_error * sum(map(abs, last_g)) + len(g)*last_error**2
                ftol = ferr + 32*float_info.epsilon*(1 + abs(last_f)) + alpha*c1*slope_error
                require(f <= last_f - c1*alpha*norm2 + ftol, label, "充分下降条件不符")
                if step == "strong_wolfe":
                    slope = math.fsum(u*v for u, v in zip(last_g, g, strict=True))
                    tol = gerr*sum(map(abs, last_g)) + last_error*sum(map(abs, g))
                    require(abs(slope) <= line[step]["c2"]*(norm2 + slope_error) + tol,
                            label, "强 Wolfe 曲率条件不符")
        previous = x, f, g, gerr

    if step in ("fixed", "armijo"):
        probes = {"analytic": 0, "low": row["dimension"], "high": 2 * row["dimension"]}[mode]
        require(row["ngev"] == len(points) and row["nfev"] == objective_trials + probes*len(points),
                case, "步长试探或差分目标调用计数不符")

    final_grad = max(map(abs, reference_gradient(name, row["x_final"], "analytic", differences)))
    require(math.isclose(row["grad_inf_final"], final_grad, rel_tol=1e-12, abs_tol=1e-12),
            case, "末点解析梯度不符")
    require(row["f_final"] == points[-1]["f"], case, "CSV 终值与轨迹不符")
    require(row["stationary_postcheck"] == (final_grad <= config["convergence"]["common_postcheck_analytic_gradient_inf_norm"]),
            case, "统一驻点判定不符")


def audit_archive(directory):
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    rows = read_records(directory / "runs.csv")
    traces = json.loads((directory / "trajectories.json").read_text(encoding="utf-8"))["cases"]
    by_id = {case["case_id"]: case for case in traces}
    expected = {(name, step, grad) for name in ("rosenbrock", "rastrigin")
                for step in ("fixed", "armijo", "strong_wolfe") for grad in ("analytic", "high", "low")}
    smoke = [row for row in rows if row["case_id"].startswith("smoke-")]
    require(len(smoke) == len(expected) and {(r["function"], r["step_mode"], r["gradient_mode"]) for r in smoke} == expected,
            directory, "短程验收组合缺失或重复")
    require(len(rows) == len(traces) == len(by_id) == 19 and {row["case_id"] for row in rows} == set(by_id),
            directory, "CSV 与轨迹编号不对应")
    for row in rows:
        case = row["case_id"]
        run = by_id[case]
        name, params = row["function"], row["parameters"]
        require(row["method"] == "steepest_descent" and row["dimension"] == config["dimension"]
                and row["x0"] == config["initial_points"][name][row["start_id"]], case, "方法、维数或起点不符")
        kind = "smoke" if case.startswith("smoke-") else "demo"
        require(case == f"{kind}-{name}-{row['step_mode']}-{row['gradient_mode']}", case, "记录编号不符")
        require(params["max_objective_calls"] == config["budget_per_run"]["max_objective_calls"]
                and params["max_iterations"] == (4 if kind == "smoke" else config["budget_per_run"]["max_iterations"]),
                case, "运行预算与验收约定不符")
        require(params["derivative_experiment"] == config["derivative_experiment"]
                and params["fixed_alpha"] == config["line_search"]["fixed_alpha"][name]
                and params["armijo"] == config["line_search"]["armijo"]
                and params["strong_wolfe"] == config["line_search"]["strong_wolfe"]
                and params["gtol"] == config["convergence"]["steepest_descent_working_gradient_inf_norm"]
                and params["postcheck_gtol"] == config["convergence"]["common_postcheck_analytic_gradient_inf_norm"],
                case, "方法参数与共同配置不符")
        require(row["nhev"] == 0 and run["postcheck_ngev"] == 1
                and 0 < row["nfev"] <= params["max_objective_calls"] and row["ngev"] >= row["nit"] + 1,
                case, "导数调用或预算不符")
        if case.startswith("smoke-"):
            require(row["start_id"] == "primary" and params["max_iterations"] == 4 and row["nit"] == 4
                    and not row["native_success"] and row["stop_reason"] == "iteration_budget",
                    case, "四步短程验收应完整记录到预算退出")
        else:
            require(case == "demo-rastrigin-strong_wolfe-analytic" and row["start_id"] == "secondary"
                    and (name, row["step_mode"], row["gradient_mode"]) == ("rastrigin", "strong_wolfe", "analytic")
                    and row["nit"] > 0 and row["native_success"] and row["stationary_postcheck"]
                    and row["stop_reason"] == "working_gradient_tolerance", case, "完整收敛示例未通过")
        audit_steps(row, run["trajectory"], config)
    return {"runs": len(rows), "accepted_steps": sum(r["nit"] for r in rows), "trajectory_points": sum(r["nit"] + 1 for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results/stage2-a")
    print(json.dumps(audit_archive(parser.parse_args().directory)))
