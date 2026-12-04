"""从仓库根目录执行 python3 -B verify_member_b_stage1.py 复跑成员 B 阶段一核验。"""

import argparse
import json
import math
from pathlib import Path

import benchmarks
from constrained_model import bound_slacks, equality, inequalities, max_violation, objective


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/member-b-stage1-verification.json"
TOL = 1e-12


def verify_model():
    """在可行区间端点、内点及各约束越界点上核验式 (1.3) 约束模型的可行性判定。"""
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
    for label, x, y, expected_feasible in samples:
        point = (x, y)
        value = objective(point)
        iq, eq, box, violation = inequalities(point), equality(point), bound_slacks(point), max_violation(point)
        passed = (
            math.isclose(value, benchmarks.rosenbrock(point), rel_tol=TOL, abs_tol=TOL)
            and (violation <= TOL) == expected_feasible
        )
        rows.append(dict(
            case=label, point=point, objective=value, inequality_slacks=iq,
            equality_residual=eq, bound_slacks=box, max_violation=violation,
            expected_feasible=expected_feasible, passed=passed,
        ))
    return rows


def verify_handoff():
    """核对成员 A 提供的十维起点与解析梯度，直接复用 benchmarks 实现与阶段一结果。"""
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    saved = json.loads((ROOT / "results/stage1-verification.json").read_text(encoding="utf-8"))
    functions = {
        "rosenbrock": (benchmarks.rosenbrock, benchmarks.rosenbrock_grad),
        "rastrigin": (benchmarks.rastrigin, benchmarks.rastrigin_grad),
    }
    rows = []
    for name, (fun, grad) in functions.items():
        for start in ("primary", "secondary"):
            x = config["initial_points"][name][start]
            value, gradient = fun(x), grad(x)
            records = {
                r["direction_id"]: r for r in saved["directional_checks"]
                if r["function"] == name and r["point_id"] == start
            }
            matched = sum(
                math.isclose(g_i, records[f"coordinate_{i}"]["analytic"], rel_tol=TOL, abs_tol=TOL)
                for i, g_i in enumerate(gradient)
            )
            rows.append(dict(
                function=name, start=start, point=x, objective=value,
                gradient_inf=max(map(abs, gradient)),
                coordinates_matched=matched, coordinates_total=len(x),
                passed=(matched == len(x)),
            ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    model, handoff = verify_model(), verify_handoff()
    passed = all(row["passed"] for row in model + handoff)
    result = {
        "model_checks": model,
        "handoff_checks": handoff,
        "summary": {
            "model_passed": sum(row["passed"] for row in model),
            "model_total": len(model),
            "starts_passed": sum(row["passed"] for row in handoff),
            "starts_total": len(handoff),
            "passed": passed,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"]))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
