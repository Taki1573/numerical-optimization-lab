"""成员 A 的阶段 2 入口。单次求解使用共同配置，--verify 运行 19 组验收算例。"""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

from benchmarks import rastrigin, rastrigin_grad, rosenbrock, rosenbrock_grad
from experiment_records import append_record
from steepest_descent import solver_settings, steepest_descent


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "stage2-a"
FUNCTIONS = {"rosenbrock": (rosenbrock, rosenbrock_grad), "rastrigin": (rastrigin, rastrigin_grad)}
STEPS = ("fixed", "armijo", "strong_wolfe")
GRADIENTS = ("analytic", "high", "low")
SMOKE_ITERATIONS = 4
RESULT_FIELDS = (
    "x_final", "f_final", "grad_inf_final", "nit", "nfev", "ngev", "nhev",
    "stop_reason", "native_success", "stationary_postcheck",
)


def run_case(config, kind, name, start, step, gradient, iterations=None, calls=None):
    settings = solver_settings(config, name)
    if iterations is not None:
        settings["max_iterations"] = iterations
    if calls is not None:
        settings["max_objective_calls"] = calls
    x0 = config["initial_points"][name][start].copy()
    fun, jac = FUNCTIONS[name]
    result = steepest_descent(
        fun, jac, x0, gradient_mode=gradient, step_mode=step, settings=settings,
    )
    row = {
        "case_id": f"{kind}-{name}-{step}-{gradient}", "function": name,
        "dimension": len(x0), "start_id": start, "x0": x0, "method": "steepest_descent",
        "gradient_mode": gradient, "step_mode": step, "parameters": settings,
    }
    row.update({key: result[key] for key in RESULT_FIELDS})
    trace = {
        "case_id": row["case_id"], "postcheck_ngev": result["postcheck_ngev"],
        "trajectory": result["trajectory"],
    }
    return row, trace


def write_results(output_dir, cases):
    """覆盖写入 runs.csv 与 trajectories.json，复跑不会追加重复记录。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "runs.csv"
    if csv_path.exists():
        csv_path.unlink()
    for row, _ in cases:
        append_record(csv_path, row)
    # 归档 CSV 统一用 LF 换行，便于跨平台比对。
    csv_path.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))

    # 每个接受点独占一行，坐标按向量显示，便于逐步查阅。
    blocks = []
    for _, trace in cases:
        header = json.dumps({k: trace[k] for k in ("case_id", "postcheck_ngev")})[:-1]
        points = ",\n".join("    " + json.dumps(p, allow_nan=False) for p in trace["trajectory"])
        blocks.append("  " + header + ', "trajectory": [\n' + points + "\n  ]}")
    json_path = output_dir / "trajectories.json"
    json_path.write_text('{"schema_version": 1, "cases": [\n' + ",\n".join(blocks) + "\n]}\n",
                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="运行 18 个短程组合及 1 个收敛示例")
    parser.add_argument("--function", choices=FUNCTIONS)
    parser.add_argument("--start", choices=("primary", "secondary"))
    parser.add_argument("--step-mode", choices=STEPS)
    parser.add_argument("--gradient-mode", choices=GRADIENTS)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--max-objective-calls", type=int)
    parser.add_argument("--output-dir", type=Path, help="生成 runs.csv 和 trajectories.json 的目录")
    args = parser.parse_args()
    config = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))

    if args.verify:
        # 验收模式固定运行 18 组 4 步短程组合 + 1 组完整收敛示例
        cases = [run_case(config, "smoke", name, "primary", step, gradient, SMOKE_ITERATIONS)
                 for name in FUNCTIONS for step in STEPS for gradient in GRADIENTS]
        cases.append(run_case(config, "demo", "rastrigin", "secondary", "strong_wolfe", "analytic"))
        output = args.output_dir or ARCHIVE
    else:
        output = args.output_dir if args.output_dir is not None else Path(mkdtemp(prefix="stage2-a-"))
        cases = [run_case(
            config, "single", args.function or "rastrigin", args.start or "secondary",
            args.step_mode or "strong_wolfe", args.gradient_mode or "analytic",
            args.max_iterations, args.max_objective_calls,
        )]
    write_results(output, cases)
    for row, _ in cases:
        print(f"{row['case_id']}: {row['stop_reason']}, nit={row['nit']}, "
              f"nfev={row['nfev']}, f={row['f_final']}")
    print(f"运行记录与轨迹已保存至 {output.resolve()}")


if __name__ == "__main__":
    main()
