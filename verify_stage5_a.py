"""阶段 5 交叉复核：用共同数学模型验算终点，并逐组列出相对 B 归档的差异。"""

import argparse
import json
from math import isclose
from pathlib import Path

from constrained_model import objective
from experiment_records import constraint_fields, read_records
from run_stage2_a import FUNCTIONS, ROOT
from stage4_b_constrained import reduced_point, solve_reduced


def verify(directory):
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    tol = config["convergence"]["common_postcheck_analytic_gradient_inf_norm"]
    reference = reduced_point(solve_reduced())
    for filename, count in (("runs.csv", 8), ("slsqp.csv", 3)):
        original = {r["case_id"]: r for r in read_records(ROOT / "results/stage3-b" / filename)}
        rows = read_records(directory / filename)
        assert len(rows) == len(original) == count and {r["case_id"] for r in rows} == original.keys()
        for row in rows:
            case, x = row["case_id"], row["x_final"]
            prior = original[case]
            for key in ("method", "function", "dimension", "start_id", "x0",
                        "parameters", "gradient_mode", "step_mode"):
                assert row[key] == prior[key], (case, key)
            if filename == "runs.csv":
                fun, gradient = FUNCTIONS[row["function"]]
                norm = max(map(abs, gradient(x)))
                assert isclose(norm, row["grad_inf_final"], abs_tol=1e-12), case
                assert (norm <= tol) == row["stationary_postcheck"], case
                assert row["nit"] <= config["budget_per_run"]["max_iterations"], case
                assert row["nfev"] <= config["budget_per_run"]["max_objective_calls"], case
            else:
                fun = objective
                for key, computed in constraint_fields(x).items():
                    a, b = computed, row[key]
                    if isinstance(a, list):
                        assert len(a) == len(b) and all(isclose(u, v, abs_tol=1e-13) for u, v in zip(a, b)), (case, key)
                    else:
                        assert isclose(a, b, abs_tol=1e-13), (case, key)
                # 一维参考解用于检查坐标精度；SLSQP 另以约束违反量衡量可行性。
                assert max(abs(u - v) for u, v in zip(x, reference)) < 1e-6, case
                assert row["native_success"] and row["max_violation"] < 1e-9, case
            assert isclose(fun(x), row["f_final"], rel_tol=1e-12, abs_tol=1e-14), case
            dx = max(abs(u - v) for u, v in zip(x, prior["x_final"]))
            changed = [k for k in prior if prior[k] != row[k]]
            print(f"{case}  终点最大坐标差 {dx:.3g}  差异字段 {', '.join(changed) or '无'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "results/stage5-a")
    verify(parser.parse_args().directory)
