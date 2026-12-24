"""步长与梯度精度交叉实验入口：先校准两档差分，再从主起点运行 18 组最速下降法。"""

import argparse
import csv
import json
from pathlib import Path

from experiment_records import append_record
from run_stage2_a import FUNCTIONS, GRADIENTS, STEPS, run_case
from steepest_descent import _difference


ROOT = Path(__file__).resolve().parent


def calibrate(config, path):
    """用非驻点解析梯度作参考，比较两档差分误差的无穷范数。"""
    fields = ("function", "start_id", "gradient_mode", "scheme", "relative_step",
              "analytic_grad_inf", "error_inf", "relative_error_inf")
    with path.open("w", encoding="utf-8", newline="") as output:
        table = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        table.writeheader()
        for name, (fun, grad) in FUNCTIONS.items():
            for start_id, x in config["initial_points"][name].items():
                reference, f = grad(x), fun(x)
                norm = max(map(abs, reference))
                errors = {}
                for mode in ("high", "low"):
                    diff = config["derivative_experiment"][mode]
                    estimate = _difference(fun, x, f, diff["scheme"], diff["relative_step"])
                    error = max(abs(a - b) for a, b in zip(estimate, reference))
                    errors[mode] = error
                    table.writerow(dict(function=name, start_id=start_id, gradient_mode=mode,
                                        **diff, analytic_grad_inf=norm, error_inf=error,
                                        relative_error_inf=error / norm))
                if not errors["high"] < errors["low"]:
                    raise ValueError(f"{name}/{start_id} 的高精度差分未优于低精度差分")


def formal_runs(config, directory):
    runs = directory / "runs.csv"
    runs.unlink(missing_ok=True)
    fields = ("case_id", "nit", "f", "grad_inf", "alpha", "postcheck_ngev")
    with (directory / "progress.csv").open("w", encoding="utf-8", newline="") as output:
        history = csv.writer(output, lineterminator="\n")
        history.writerow(fields)
        for name in FUNCTIONS:
            for step in STEPS:
                for mode in GRADIENTS:
                    row, trace = run_case(config, "stage3", name, "primary", step, mode)
                    append_record(runs, row)
                    # 记录前 10 步、每 100 步及终点；解析驻点复核调用次数在终点单列。
                    for point in trace["trajectory"]:
                        nit = point["iteration"]
                        last = nit == row["nit"]
                        if nit <= 10 or nit % 100 == 0 or last:
                            history.writerow((row["case_id"], nit, point["f"], point["grad_inf"],
                                              point["alpha"], trace["postcheck_ngev"] if last else None))
                    print(f"{row['case_id']}: {row['stop_reason']}, "
                          f"nit={row['nit']}, nfev={row['nfev']}, ngev={row['ngev']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage3-a")
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    calibrate(config, directory / "calibration.csv")
    print("两种函数的主、次起点均已通过差分精度校准。", flush=True)
    formal_runs(config, directory)


if __name__ == "__main__":
    main()
