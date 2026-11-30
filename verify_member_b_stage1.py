"""从仓库根目录执行 python3 -B verify_member_b_stage1.py 复跑成员 B 阶段一。"""

import argparse
import json
import math
from pathlib import Path
from sys import float_info

import benchmarks
from constrained_model import bound_slacks, equality, inequalities, max_violation, objective

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/member-b-stage1-verification.json"
# 这些检查点的约束表达式仅含少量四则运算，数值量级约为 1。
MODEL_ATOL = 32 * float_info.epsilon


def verify_model():
    left, right = 1 / 3, math.sqrt(3) - 1
    samples = [
        ("lower_endpoint", left, 1 - 2 * left, True),
        ("feasible_reference", 0.5, 0.0, True),
        ("upper_endpoint", right, 1 - 2 * right, True),
        ("below_lower_endpoint", left - 0.001, 1 - 2 * (left - 0.001), False),
        ("above_upper_endpoint", right + 0.001, 1 - 2 * (right + 0.001), False),
        ("positive_equality", 0.5, 0.125, False),
        ("negative_equality", 0.5, -0.125, False),
        ("x0_below_bound", -0.125, 0.0, False),
        ("x0_above_bound", 1.125, 0.0, False),
        ("x1_below_bound", 0.5, -0.625, False),
        ("x1_above_bound", 0.5, 2.125, False),
    ]
    rows = []
    for label, x, y, feasible in samples:
        point = (x, y)
        value = objective(point)
        iq, eq, box, violation = inequalities(point), equality(point), bound_slacks(point), max_violation(point)
        # 独立按原式左边减右边计算不等式超限，不引用生产代码中的 BOUNDS。
        excess = (x + 2*y - 1, x*x + y - 1, x*x - y - 1)
        box_excess = (-x, x - 1, -0.5 - y, y - 2)
        eq_reference = y - (1 - 2*x)
        # 展开式是式 (1.3) 的独立目标值参照。
        value_reference = 100*y*y - 200*y*x*x + 100*x**4 + x*x - 2*x + 1
        expected_violation = max(abs(eq_reference), *excess, *box_excess)
        passed = (
            math.isclose(value, value_reference, rel_tol=MODEL_ATOL, abs_tol=MODEL_ATOL)
            and math.isclose(eq, eq_reference, rel_tol=0, abs_tol=MODEL_ATOL)
            and all(abs(s + e) <= MODEL_ATOL for s, e in zip(iq + box, excess + box_excess, strict=True))
            and abs(violation - expected_violation) <= MODEL_ATOL
            and (violation <= MODEL_ATOL) == feasible
        )
        rows.append(dict(case=label, point=point, objective=value, inequality_slacks=iq,
                         equality_residual=eq, bound_slacks=box, max_violation=violation,
                         expected_feasible=feasible, passed=passed))
    return rows


def handoff_numbers():
    """读取交接表而非重用计算结果。数值精度按表中实际显示的小数位数解释。"""
    rows = {}
    for line in (ROOT / "HANDOFF.md").read_text(encoding="utf-8").splitlines():
        cells = [value.strip() for value in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0] in ("Rosenbrock", "Rastrigin"):
            rows[(cells[0].lower(), cells[1])] = cells[2:]
    return rows


def within_display_precision(value, printed):
    # 表中的整数为这两组 Rosenbrock 特例的精确理论值，其余为六位小数。
    decimals = len(printed.partition(".")[2])
    rounding = 0.5 * 10**(-decimals) if decimals else 0.0
    return abs(value - float(printed)) <= rounding + 8 * math.ulp(value)


def verify_handoff():
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    saved = json.loads((ROOT / "results/stage1-verification.json").read_text(encoding="utf-8"))
    printed = handoff_numbers()
    h = saved["difference_step"]
    if not math.isfinite(h) or h <= 0:
        raise ValueError("方向导数核对需要正的有限差分步长")
    rows = []
    functions = {
        "rosenbrock": (benchmarks.rosenbrock, benchmarks.rosenbrock_grad),
        "rastrigin": (benchmarks.rastrigin, benchmarks.rastrigin_grad),
    }
    for name, (fun, grad) in functions.items():
        for start in ("primary", "secondary"):
            x = config["initial_points"][name][start]
            n = config["dimension"]
            if len(x) != n or n != saved["dimension"] or n < 10:
                raise ValueError(f"{name}/{start} 的维度与配置或归档不一致")
            value, gradient = fun(x), grad(x)
            norm = max(map(abs, gradient))
            f_display, g_display = printed[(name, start)]
            records = {r["direction_id"]: r for r in saved["directional_checks"]
                       if r["function"] == name and r["point_id"] == start}
            matching = []
            differences = []
            for i, g_i in enumerate(gradient):
                record = records[f"coordinate_{i}"]
                delta = abs(g_i - record["central_difference"])
                differences.append(delta)
                # 坐标方向中心差分：Rosenbrock 四次项的截断误差为 400|xᵢ|h²
                # (末坐标为二次项)，Rastrigin 的三阶导数模界为 80π³。
                # 留 32ε·(1+|f|)/h 给浮点求值与两次近似值作差。
                if name == "rosenbrock":
                    truncation = 400 * abs(x[i]) * h*h if i < n - 1 else 0.0
                else:
                    truncation = (80 * math.pi**3 / 6) * h*h
                tolerance = truncation + 32 * float_info.epsilon * (1 + abs(value)) / h
                matching.append(
                    record["point"] == x
                    and record["direction"] == [float(i == j) for j in range(n)]
                    and abs(g_i - record["analytic"]) <= 8 * math.ulp(g_i)
                    and delta <= tolerance
                )
            rows.append(dict(function=name, start=start, point=x, objective=value, gradient_inf=norm,
                             handoff_display=[f_display, g_display],
                             saved_coordinates_passed=sum(matching), coordinates_total=n,
                             largest_saved_difference_error=max(differences),
                             passed=(within_display_precision(value, f_display)
                                     and within_display_precision(norm, g_display) and all(matching))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    model, handoff = verify_model(), verify_handoff()
    passed = all(row["passed"] for row in model + handoff)
    result = {"model_checks": model, "handoff_checks": handoff,
              "summary": {"model_passed": sum(row["passed"] for row in model),
                          "model_total": len(model), "starts_passed": sum(row["passed"] for row in handoff),
                          "starts_total": len(handoff), "passed": passed}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
