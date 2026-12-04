"""使用 SciPy 的 SLSQP 求解式 (1.3) 二维约束 Rosenbrock 问题，并按仓库统一字段保存结果。"""

import json
from pathlib import Path
from scipy.optimize import minimize

from benchmarks import rosenbrock_grad
from constrained_model import BOUNDS, equality, inequalities, objective
from experiment_records import constraint_fields


START = (0.5, 0.0)
OPTIONS = {"ftol": 1e-9}


# SLSQP 求解器（传入二维解析梯度）
def solve_slsqp(x0):
    constraints = [
        {"type": "eq", "fun": equality},
        {"type": "ineq", "fun": inequalities},
    ]
    return minimize(
        objective, x0, method="SLSQP", jac=rosenbrock_grad,
        bounds=BOUNDS, constraints=constraints, options=OPTIONS,
    )


if __name__ == "__main__":
    result = solve_slsqp(START)
    # 按 configs/experiments.json + experiment_records.py 统一字段对齐；SLSQP 的 stationary_postcheck 留空
    record = {
        "case_id": "slsqp-constrained-rosenbrock-feasible",
        "function": "constrained_rosenbrock",
        "dimension": len(START),
        "start_id": "feasible",
        "x0": list(START),
        "method": "SLSQP",
        "gradient_mode": "analytic",
        "step_mode": None,
        "parameters": OPTIONS,
        "x_final": result.x.tolist(),
        "f_final": float(result.fun),
        "grad_inf_final": None,
        "nit": int(result.nit),
        "nfev": int(result.nfev),
        "ngev": int(result.njev),
        "nhev": 0,
        "stop_reason": str(result.message),
        "native_success": bool(result.success),
        "stationary_postcheck": None,
        **constraint_fields(result.x),
    }
    output_path = Path(__file__).resolve().parent / "results" / "slsqp-first-run.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
