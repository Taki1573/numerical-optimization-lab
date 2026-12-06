"""核查成员 A 两档梯度的校准、18 组实验的参数、计数、终点与退出原因。"""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose, ulp
from pathlib import Path

from experiment_records import fieldnames, read_records
from run_stage2_a import FUNCTIONS, GRADIENTS, ROOT, STEPS
from steepest_descent import solver_settings
from verify_stage2_archive import working_gradient


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_calibration(rows, config):
    observed = {}
    for row in rows:
        name, start, mode = row["function"], row["start_id"], row["gradient_mode"]
        x = config["initial_points"][name][start]
        fun, grad = FUNCTIONS[name]
        f, exact = fun(x), grad(x)
        diff = config["derivative_experiment"][mode]
        approximate = working_gradient(name, x, f, mode, config["derivative_experiment"])
        norm = max(map(abs, exact))
        error = float(row["error_inf"])
        expected_error = max(abs(a-b) for a, b in zip(approximate, exact))
        # 跨平台差分商的舍入误差与目标值的机器间距除以步长同阶。
        assert norm > 0 and isclose(float(row["analytic_grad_inf"]), norm), (name, start, mode)
        assert row["scheme"] == diff["scheme"] and float(row["relative_step"]) == diff["relative_step"]
        assert error >= 0 and isclose(error, expected_error, abs_tol=2*ulp(f)/diff["relative_step"])
        assert isclose(float(row["relative_error_inf"]), error / norm)
        observed[name, start, mode] = error
    points = [(name, start) for name in FUNCTIONS for start in config["initial_points"][name]]
    assert len(rows) == len(observed) == 2*len(points)
    assert all(observed[n, s, "high"] < observed[n, s, "low"] for n, s in points)


def check_run(row, samples, config):
    case, name, mode, step = row["case_id"], row["function"], row["gradient_mode"], row["step_mode"]
    assert case == f"stage3-{name}-{step}-{mode}", case
    x0, x = row["x0"], row["x_final"]
    nit, nfev, ngev = row["nit"], row["nfev"], row["ngev"]
    settings = solver_settings(config, name)
    assert row["parameters"] == settings and row["method"] == "steepest_descent", case
    assert row["start_id"] == "primary" and x0 == config["initial_points"][name]["primary"], case
    assert len(x) == row["dimension"] == config["dimension"] and row["nhev"] == 0, case
    assert all(row[key] is None for key in fieldnames()[len(config["result_fields"]):]), case
    scheme = "analytic" if mode == "analytic" else config["derivative_experiment"][mode]["scheme"]
    probes = {"analytic": 0, "forward": len(x), "central": 2*len(x)}[scheme]
    assert 0 <= nit <= settings["max_iterations"] and nit+1 <= ngev, case
    assert nit+1 + probes*ngev <= nfev <= settings["max_objective_calls"], case
    if step in ("fixed", "armijo"):
        assert ngev == nit+1, case
    if step == "fixed" and row["stop_reason"] != "objective_budget":
        assert nfev == (1+probes)*(nit+1), case
    fun, grad = FUNCTIONS[name]
    assert isclose(float(samples[0]["f"]), fun(x0)) and isclose(row["f_final"], fun(x)), case
    norm = max(map(abs, grad(x)))
    assert isclose(norm, row["grad_inf_final"], abs_tol=1e-12), case
    assert row["stationary_postcheck"] == (norm <= settings["postcheck_gtol"]), case
    indices = sorted({*range(min(nit, 10)+1), *range(100, nit+1, 100), nit})
    assert [int(s["nit"]) for s in samples] == indices, case
    assert all(s["postcheck_ngev"] == "" for s in samples[:-1]) and samples[-1]["postcheck_ngev"] == "1", case
    work = float(samples[-1]["grad_inf"])
    estimate = working_gradient(name, x, fun(x), mode, config["derivative_experiment"])
    h = 1 if mode == "analytic" else config["derivative_experiment"][mode]["relative_step"]
    assert isclose(work, max(map(abs, estimate)), abs_tol=2*ulp(fun(x))/h + 1e-12), case
    assert row["f_final"] == float(samples[-1]["f"]), case
    reason = row["stop_reason"]
    assert row["native_success"] == (work <= settings["gtol"]) == (reason == "working_gradient_tolerance"), case
    if not row["native_success"]:
        assert ((reason == "iteration_budget" and nit == settings["max_iterations"])
                or (reason == "objective_budget" and nfev == settings["max_objective_calls"])
                or (reason == "line_search_failed" and step != "fixed")), case


def verify(directory):
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    check_calibration(table(directory / "calibration.csv"), config)
    rows = read_records(directory / "runs.csv")
    expected = {(name, step, mode) for name in FUNCTIONS for step in STEPS for mode in GRADIENTS}
    assert {(r["function"], r["step_mode"], r["gradient_mode"]) for r in rows} == expected
    samples = defaultdict(list)
    for s in table(directory / "progress.csv"):
        samples[s["case_id"]].append(s)
    assert len(rows) == len(samples) == len(expected) and set(samples) == {r["case_id"] for r in rows}
    for r in rows:
        check_run(r, samples[r["case_id"]], config)
    print(f"校准与正式实验归档核验通过，共 {len(rows)} 组。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "results/stage3-a")
    verify(parser.parse_args().directory)
