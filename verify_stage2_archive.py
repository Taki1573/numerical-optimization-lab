"""复用 benchmarks 与差分定义，逐步核验阶段二归档的迭代轨迹与运行记录。"""

import argparse
import json
import math
from pathlib import Path

from benchmarks import rastrigin, rastrigin_grad, rosenbrock, rosenbrock_grad
from experiment_records import read_records
from steepest_descent import _difference


ROOT = Path(__file__).resolve().parent
FUNCTIONS = {
    "rosenbrock": (rosenbrock, rosenbrock_grad),
    "rastrigin": (rastrigin, rastrigin_grad),
}
TOL = 1e-9


def working_gradient(name, x, f, mode, differences):
    """复用 benchmarks 与自编差分，避免在此处重复实现目标函数与梯度公式。"""
    fun, grad = FUNCTIONS[name]
    if mode == "analytic":
        return grad(x)
    diff = differences[mode]
    return list(_difference(fun, tuple(x), f, diff["scheme"], diff["relative_step"]))


def require(condition, case, detail):
    if not condition:
        raise ValueError(f"{case}: {detail}")


def audit_steps(row, points, config):
    case, name, mode, step = row["case_id"], row["function"], row["gradient_mode"], row["step_mode"]
    fun, grad_analytic = FUNCTIONS[name]
    differences, line = config["derivative_experiment"], config["line_search"]
    require(len(points) == row["nit"] + 1, case, "轨迹长度与 nit 不符")
    require(points[0]["x"] == row["x0"] and points[-1]["x"] == row["x_final"], case, "起点或终点不符")
    require(points[0]["alpha"] is None, case, "初始点步长须为空")

    previous = None
    objective_trials = 1  # 初始点本身；固定步长与 Armijo 的试探次数可由步长还原
    for index, point in enumerate(points):
        x = point["x"]
        label = f"{case}/{index}"
        f = fun(x)
        g = working_gradient(name, x, f, mode, differences)
        require(point["iteration"] == index and len(x) == row["dimension"], label, "维度或迭代编号不符")
        require(math.isclose(point["f"], f, rel_tol=TOL, abs_tol=TOL), label, "目标值不符")
        require(math.isclose(point["grad_inf"], max(map(abs, g)), rel_tol=TOL, abs_tol=TOL),
                label, "工作梯度范数不符")
        if previous is not None:
            last_x, last_f, last_g = previous
            alpha = point["alpha"]
            require(alpha > 0 and math.isfinite(alpha), label, "步长须为正有限数")
            for old, new, gi in zip(last_x, x, last_g):
                require(math.isclose(new, old - alpha * gi, rel_tol=TOL, abs_tol=TOL),
                        label, "更新方向或步长不符")
            if step == "fixed":
                require(alpha == line["fixed_alpha"][name], label, "定值步长不符")
                objective_trials += 1
            else:
                if step == "armijo":
                    candidate = line["armijo"]["initial_alpha"]
                    while candidate > alpha:
                        candidate *= line["armijo"]["shrink_factor"]
                        objective_trials += 1
                    require(candidate == alpha, label, "步长不在回溯序列上")
                    objective_trials += 1
                c1 = line[step]["c1"]
                norm2 = math.fsum(v * v for v in last_g)
                require(f <= last_f - c1 * alpha * norm2 + TOL * (1 + abs(last_f)), label, "充分下降条件不符")
                if step == "strong_wolfe":
                    slope = math.fsum(u * v for u, v in zip(last_g, g))
                    require(abs(slope) <= line["strong_wolfe"]["c2"] * norm2 + TOL * (1 + norm2),
                            label, "强 Wolfe 曲率条件不符")
        previous = x, f, g

    if step in ("fixed", "armijo"):
        probes = {"analytic": 0, "low": row["dimension"], "high": 2 * row["dimension"]}[mode]
        require(row["ngev"] == len(points) and row["nfev"] == objective_trials + probes * len(points),
                case, "步长试探或差分目标调用计数不符")

    final_grad = max(map(abs, grad_analytic(row["x_final"])))
    require(math.isclose(row["grad_inf_final"], final_grad, rel_tol=TOL, abs_tol=TOL), case, "末点解析梯度不符")
    require(row["f_final"] == points[-1]["f"], case, "CSV 终值与轨迹不符")
    require(row["stationary_postcheck"] == (final_grad <= config["convergence"]["common_postcheck_analytic_gradient_inf_norm"]),
            case, "统一驻点判定不符")


def audit_archive(directory):
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    rows = read_records(directory / "runs.csv")
    traces = json.loads((directory / "trajectories.json").read_text(encoding="utf-8"))["cases"]
    by_id = {case["case_id"]: case for case in traces}
    expected = {
        (name, step, grad)
        for name in ("rosenbrock", "rastrigin")
        for step in ("fixed", "armijo", "strong_wolfe")
        for grad in ("analytic", "high", "low")
    }
    smoke = [row for row in rows if row["case_id"].startswith("smoke-")]
    require(len(smoke) == len(expected)
            and {(r["function"], r["step_mode"], r["gradient_mode"]) for r in smoke} == expected,
            directory, "短程验收组合缺失或重复")
    require(len(rows) == len(traces) == 19 and {row["case_id"] for row in rows} == set(by_id),
            directory, "CSV 与轨迹编号不对应")

    for row in rows:
        case = row["case_id"]
        run = by_id[case]
        params = row["parameters"]
        require(row["nhev"] == 0 and run["postcheck_ngev"] == 1
                and 0 < row["nfev"] <= params["max_objective_calls"] and row["ngev"] >= row["nit"] + 1,
                case, "导数调用或预算不符")
        if case.startswith("smoke-"):
            require(row["nit"] == 4 and not row["native_success"] and row["stop_reason"] == "iteration_budget",
                    case, "四步短程验收应完整记录到预算退出")
        else:
            require(case == "demo-rastrigin-strong_wolfe-analytic" and row["nit"] > 0
                    and row["native_success"] and row["stationary_postcheck"]
                    and row["stop_reason"] == "working_gradient_tolerance", case, "完整收敛示例未通过")
        audit_steps(row, run["trajectory"], config)
    return {
        "runs": len(rows),
        "accepted_steps": sum(r["nit"] for r in rows),
        "trajectory_points": sum(r["nit"] + 1 for r in rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "results/stage2-a")
    print(json.dumps(audit_archive(parser.parse_args().directory)))
