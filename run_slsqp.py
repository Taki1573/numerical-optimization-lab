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

def run_slsqp_case(start_id, x0):
    result = solve_slsqp(x0)
    record = {
        "case_id": f"slsqp-constrained-rosenbrock-{start_id}",
        "function": "constrained_rosenbrock",
        "dimension": len(x0),
        "start_id": start_id,
        "x0": list(x0),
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
    return record

if __name__ == "__main__":
    output_path = Path(__file__).resolve().parent / "results" / "slsqp-first-run.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(run_slsqp_case("feasible", START), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
