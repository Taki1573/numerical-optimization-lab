"""使用 SciPy 的 SLSQP 算法求解式 (1.3) 二维约束 Rosenbrock 问题。"""

import json
from pathlib import Path
from scipy.optimize import minimize

from benchmarks import rosenbrock_grad
from constrained_model import BOUNDS, equality, inequalities, objective
from experiment_records import constraint_fields


# 默认可行起点与 SLSQP 内部终止容差（非直接坐标误差界，需配合独立参考解复核）
START = (0.5, 0.0)
OPTIONS = {"ftol": 1e-9}


def solve_slsqp(x0):
    """从初始点 x0 调用 SLSQP 求解原二维约束问题。

    向求解器提供目标函数的解析梯度 rosenbrock_grad，约束雅可比矩阵由
    SLSQP 通过有限差分估计；eq 返回有符号残差，ineq 返回三条非负松弛量。
    """
    constraints = [
        {"type": "eq", "fun": equality},
        {"type": "ineq", "fun": inequalities},
    ]
    return minimize(
        objective, x0, method="SLSQP", jac=rosenbrock_grad,
        bounds=BOUNDS, constraints=constraints, options=OPTIONS,
    )


def run_slsqp_case(start_id, x0):
    """运行单组 SLSQP 算例，并附带全部不等式、等式、边界松弛量及最大违反量。"""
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
        # 约束问题不以无约束梯度范数作驻点判据，改为另行核对可行性与切向驻点残差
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
        json.dumps(
            run_slsqp_case("feasible", START),
            indent=2, ensure_ascii=False, allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
