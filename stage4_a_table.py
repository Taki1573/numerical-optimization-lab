"""从成员 A 的正式终点生成阶段 4 报告中的误差与代价表。"""

from pathlib import Path

from experiment_records import read_records


SOURCE = Path(__file__).resolve().parent / "results/stage3-a/runs.csv"
STEP = {"fixed": "定值", "armijo": "Armijo", "strong_wolfe": "强 Wolfe"}
GRADIENT = {"analytic": "解析", "high": "中心", "low": "前向"}
EXIT = {
    "iteration_budget": "迭代上限",
    "objective_budget": "目标调用上限",
    "working_gradient_tolerance": "工作梯度达标",
    "line_search_failed": "线搜索失败",
}


def main():
    runs = read_records(SOURCE)
    # 两个函数的全局最小值均为零，最优向量分别为全 1 和全 0。
    for name, optimum in (("Rosenbrock", 1.0), ("Rastrigin", 0.0)):
        print(f"### {name}\n")
        print("| 步长 | 梯度 | 目标差距 | 解距离 | 解析残量 | nit | nfev | ngev | 退出原因 | 驻点复核 |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for row in runs:
            if row["function"] != name.lower():
                continue
            distance = max(abs(x - optimum) for x in row["x_final"])
            cells = [
                STEP[row["step_mode"]], GRADIENT[row["gradient_mode"]],
                f"{row['f_final']:.7g}", f"{distance:.6g}", f"{row['grad_inf_final']:.7g}",
                str(row["nit"]), str(row["nfev"]), str(row["ngev"]),
                EXIT[row["stop_reason"]], "达标" if row["stationary_postcheck"] else "未达标",
            ]
            print("| " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()
