"""从成员 A 的 18 个正式终点出发，用解析梯度和强 Wolfe 步长继续最速下降。"""
import argparse
import json
from math import isclose
from pathlib import Path

from experiment_records import append_record, read_records
from run_stage2_a import FUNCTIONS, RESULT_FIELDS, ROOT
from steepest_descent import solver_settings, steepest_descent


FORMAL = ROOT / "results/stage3-a/runs.csv"


def refinement_settings(config, name):
    settings = solver_settings(config, name)
    # 从正式终点开始单独计数，预算上限为正式实验的两倍，两项梯度阈值沿用共同配置。
    settings["max_iterations"] *= 2
    settings["max_objective_calls"] *= 2
    return settings


def run(config, sources, path):
    if path.resolve() == FORMAL:
        raise ValueError("请选择独立的最终结果目录，保留正式实验输入。")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    for source in sources:
        name, start = source["function"], source["case_id"]
        x0 = source["x_final"]
        settings = refinement_settings(config, name)
        fun, grad = FUNCTIONS[name]
        result = steepest_descent(fun, grad, x0, gradient_mode="analytic",
                                  step_mode="strong_wolfe", settings=settings)
        row = dict(case_id=start + "-refined", function=name, dimension=len(x0),
                   start_id=start, x0=x0, method="steepest_descent", gradient_mode="analytic",
                   step_mode="strong_wolfe", parameters=settings)
        row.update({key: result[key] for key in RESULT_FIELDS})
        append_record(path, row)


def check(config, sources, rows):
    original = {source["case_id"]: source for source in sources}
    assert len(original) == len(rows) == 18 and set(original) == {r["start_id"] for r in rows}
    for r in rows:
        source = original[r["start_id"]]
        name, x = source["function"], r["x_final"]
        case = source["case_id"]
        assert r["case_id"] == case + "-refined" and r["x0"] == source["x_final"], case
        assert r["function"] == name and len(x) == r["dimension"] == source["dimension"], case
        assert (r["method"], r["gradient_mode"], r["step_mode"]) == (
            "steepest_descent", "analytic", "strong_wolfe"), case
        settings = refinement_settings(config, name)
        assert r["parameters"] == settings, case
        fun, grad = FUNCTIONS[name]
        norm = max(map(abs, grad(x)))
        assert isclose(r["f_final"], fun(x), abs_tol=1e-13), case
        assert isclose(r["grad_inf_final"], norm, abs_tol=1e-12), case
        assert norm <= settings["postcheck_gtol"] and r["stationary_postcheck"], case
        assert r["native_success"] and r["stop_reason"] == "working_gradient_tolerance", case
        assert 0 <= r["nit"] <= settings["max_iterations"] and r["nhev"] == 0, case
        assert r["nit"] + 1 <= r["ngev"] <= r["nfev"] <= settings["max_objective_calls"], case
        assert (r["nit"] == 0) == source["stationary_postcheck"], case
        if r["nit"] == 0:
            assert x == r["x0"] and r["nfev"] == r["ngev"] == 1, case
    peak = max(r["grad_inf_final"] for r in rows)
    print(f"已逐一核验 18 个最终点，最大解析梯度无穷范数 {peak:.12g}。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FORMAL.parent / "refined")
    parser.add_argument("--check", action="store_true", help="核验指定目录中的最终驻点记录")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    sources = read_records(FORMAL)
    path = args.output_dir / "runs.csv"
    if args.check:
        check(config, sources, read_records(path))
    else:
        run(config, sources, path)
