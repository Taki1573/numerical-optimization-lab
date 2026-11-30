"""成员 A 的阶段 2 入口。单次求解使用共同配置，--verify 运行有界验收算例。"""
import argparse
import json
import math
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory, mkdtemp

from benchmarks import rastrigin, rastrigin_grad, rosenbrock, rosenbrock_grad
from experiment_records import append_record, read_records
from steepest_descent import solver_settings, steepest_descent


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results" / "stage2-a"
FUNCTIONS = {"rosenbrock": (rosenbrock, rosenbrock_grad), "rastrigin": (rastrigin, rastrigin_grad)}
STEPS = ("fixed", "armijo", "strong_wolfe")
GRADIENTS = ("analytic", "high", "low")
SMOKE_ITERATIONS = 4
RESULT_FIELDS = ("x_final", "f_final", "grad_inf_final", "nit", "nfev", "ngev", "nhev",
                 "stop_reason", "native_success", "stationary_postcheck")


def run_case(config, kind, name, start, step, gradient, iterations=None, calls=None):
    settings = solver_settings(config, name)
    if iterations is not None:
        settings["max_iterations"] = iterations
    if calls is not None:
        settings["max_objective_calls"] = calls
    x0 = config["initial_points"][name][start].copy()
    fun, jac = FUNCTIONS[name]
    actual_f = attempted_g = complete_g = 0
    last_g_complete = False

    def measured_f(x):
        nonlocal actual_f
        actual_f += 1
        return fun(x)

    def measured_g(x):
        nonlocal attempted_g, complete_g, last_g_complete
        attempted_g += 1
        last_g_complete = False
        values = tuple(jac(x))
        last_g_complete = len(values) == len(x) and all(math.isfinite(v) for v in values)
        complete_g += int(last_g_complete)
        return values

    result = steepest_descent(measured_f, measured_g, x0, gradient_mode=gradient,
                              step_mode=step, settings=settings)
    # 无效试探梯度保留在尝试次数里。ngev 只计算完整的工作梯度。
    post_attempt = int(result["f_final"] is not None)
    post_complete = result["grad_inf_final"] is not None
    working_complete = result["ngev"] if gradient == "analytic" else 0
    counts_ok = (result["nfev"] == actual_f and result["postcheck_ngev"] == post_attempt
                 and complete_g == working_complete + int(post_complete)
                 and attempted_g >= working_complete + post_attempt)
    if gradient != "analytic":
        counts_ok = counts_ok and attempted_g == post_attempt
    if post_attempt:
        counts_ok = counts_ok and last_g_complete == post_complete
    if not counts_ok:
        raise ValueError(f"{name}/{step}/{gradient} 的记录与实际调用次数不符")

    row = {"case_id": f"{kind}-{name}-{step}-{gradient}", "function": name,
           "dimension": len(x0), "start_id": start, "x0": x0, "method": "steepest_descent",
           "gradient_mode": gradient, "step_mode": step, "parameters": settings}
    row.update({key: result[key] for key in RESULT_FIELDS})
    trace = {"case_id": row["case_id"], "postcheck_ngev": result["postcheck_ngev"],
             "trajectory": result["trajectory"]}
    return row, trace


def verify_case(row, trace, *, convergence_demo):
    """核对步数、预算、目标函数和解析驻点。调用次数由 run_case 独立计数。"""
    def require(condition, description):
        if not condition:
            raise ValueError(f"{row['case_id']}: {description}")

    fun, jac = FUNCTIONS[row["function"]]
    history = trace["trajectory"]
    settings = row["parameters"]
    require(len(history) == row["nit"] + 1 and row["nit"] > 0, "轨迹长度或迭代数有误")
    require(history[0]["x"] == row["x0"] and history[-1]["x"] == row["x_final"], "首末点有误")
    require(row["nit"] <= settings["max_iterations"], "超迭代预算")
    require(row["nit"] < row["nfev"] <= settings["max_objective_calls"], "目标调用预算或计数有误")
    require(row["ngev"] >= len(history) and row["nhev"] == 0, "导数计数有误")
    require(trace["postcheck_ngev"] == 1, "解析梯度复核开销有误")
    for k, point in enumerate(history):
        require(point["iteration"] == k and len(point["x"]) == row["dimension"], "轨迹点有误")
        require(math.isclose(point["f"], fun(point["x"]), rel_tol=1e-12, abs_tol=1e-13),
                "轨迹目标值未能复现")
        require(math.isfinite(point["grad_inf"]) and point["grad_inf"] >= 0, "工作梯度范数有误")
        if k:
            require(point["alpha"] > 0 and math.isfinite(point["alpha"]), "接受步长有误")
            if row["step_mode"] == "fixed":
                require(point["alpha"] == settings["fixed_alpha"], "定值步长有误")
            else:
                require(point["f"] <= history[k - 1]["f"], "线搜索接受了上升步")
    exact_norm = max(map(abs, jac(row["x_final"])))
    require(row["f_final"] == history[-1]["f"] and
            math.isclose(exact_norm, row["grad_inf_final"], rel_tol=1e-12, abs_tol=1e-13),
            "终点目标值或解析梯度范数有误")
    require(row["stationary_postcheck"] == (exact_norm <= settings["postcheck_gtol"]), "驻点复核有误")
    require(row["native_success"] == (history[-1]["grad_inf"] <= settings["gtol"]), "工作梯度停止判定有误")
    if convergence_demo:
        require(row["native_success"] and row["stationary_postcheck"], "示例未达到收敛容差")
    else:
        require(row["nit"] == SMOKE_ITERATIONS or row["native_success"], "短程验收中的非预期退出")


def publish_pair(csv_path, json_path, target):
    """两文件共同提交。并发写者须重试；第二次替换失败时恢复原 CSV。"""
    lock = target / ".stage2-a-publishing"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise RuntimeError(f"输出目录正在发布另一组结果：{target}") from exc

    destination = target / csv_path.name
    backup = csv_path.with_name("previous.csv")
    try:
        if destination.exists() or destination.is_symlink():
            copy2(destination, backup, follow_symlinks=False)
        csv_path.replace(destination)
        try:
            json_path.replace(target / json_path.name)
        except OSError:
            if backup.exists() or backup.is_symlink():
                backup.replace(destination)
            else:
                destination.unlink()
            raise
    finally:
        lock.rmdir()


def write_results(output_dir, cases):
    """完整生成并回读两种格式后再替换目标文件，复跑不会追加重复记录。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        csv_path = Path(temp) / "runs.csv"
        json_path = Path(temp) / "trajectories.json"
        for row, _ in cases:
            append_record(csv_path, row)
        rows = read_records(csv_path)
        if len(rows) != len(cases) or any(
            any(restored[key] != value for key, value in row.items())
            for restored, (row, _) in zip(rows, cases)
        ):
            raise ValueError("共用 CSV 读写结果不一致")
        # 库写入的 CSV 可使用 CRLF，Git 中的归档统一用 LF。
        csv_path.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))
        # 每个接受点独占一行，坐标按向量显示，便于逐步查阅和对比版本。
        blocks = []
        for _, trace in cases:
            header = json.dumps({k: trace[k] for k in ("case_id", "postcheck_ngev")})[:-1]
            points = ",\n".join("    " + json.dumps(p, allow_nan=False) for p in trace["trajectory"])
            blocks.append('  ' + header + ', "trajectory": [\n' + points + '\n  ]}')
        json_path.write_text('{"schema_version": 1, "cases": [\n' + ",\n".join(blocks) + '\n]}\n',
                             encoding="utf-8")
        restored = json.loads(json_path.read_text(encoding="utf-8"))
        if restored["cases"] != [trace for _, trace in cases]:
            raise ValueError("轨迹 JSON 读写结果不一致")
        publish_pair(csv_path, json_path, output_dir)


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
        if any(v is not None for v in (args.function, args.start, args.step_mode, args.gradient_mode,
                                       args.max_iterations, args.max_objective_calls)):
            parser.error("--verify 使用固定验收矩阵；修改单次运行设置请去掉 --verify")
        cases = [run_case(config, "smoke", name, "primary", step, gradient, SMOKE_ITERATIONS)
                 for name in FUNCTIONS for step in STEPS for gradient in GRADIENTS]
        cases.append(run_case(config, "demo", "rastrigin", "secondary", "strong_wolfe", "analytic"))
        for row, trace in cases:
            verify_case(row, trace, convergence_demo=row["case_id"].startswith("demo-"))
        output = args.output_dir or ARCHIVE
    else:
        if any(n is not None and n < 0 for n in (args.max_iterations, args.max_objective_calls)):
            parser.error("预算必须为非负整数")
        output = args.output_dir if args.output_dir is not None else Path(mkdtemp(prefix="stage2-a-"))
        if output.resolve() == ARCHIVE.resolve():
            parser.error("阶段 2 验收目录保留给 --verify；请另选单次运行目录")
        cases = [run_case(config, "single", args.function or "rastrigin", args.start or "secondary",
                          args.step_mode or "strong_wolfe", args.gradient_mode or "analytic",
                          args.max_iterations, args.max_objective_calls)]
    write_results(output, cases)
    for row, _ in cases:
        print(f"{row['case_id']}: {row['stop_reason']}, nit={row['nit']}, "
              f"nfev={row['nfev']}, f={row['f_final']}")
    print(f"运行记录与轨迹已保存至 {output.resolve()}")


if __name__ == "__main__":
    main()
