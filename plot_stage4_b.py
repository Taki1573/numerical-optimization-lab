from pathlib import Path

import matplotlib.pyplot as plt

from constrained_model import BOUNDS
from stage4_b_constrained import FEASIBLE_INTERVAL, reduced_point, solve_reduced


OUTPUT = Path(__file__).resolve().parent / "results/stage4-b/feasible_set.png"


def draw_feasible_set(ax):
    # 整条等式线在 x₀ 变量边界内的两个端点。
    a = reduced_point(BOUNDS[0][0])
    b = reduced_point(BOUNDS[0][1])
    ax.plot([a[0], b[0]], [a[1], b[1]], "--",
            color="0.55", label=r"$2x_0+x_1=1$")

    # 把可行区间的两个端点转换成二维坐标。
    left = reduced_point(FEASIBLE_INTERVAL[0])
    right = reduced_point(FEASIBLE_INTERVAL[1])
    ax.plot([left[0], right[0]], [left[1], right[1]],
            color="tab:blue", linewidth=3, marker="o", label="Feasible segment")
    x, y =reduced_point(solve_reduced())
    ax.scatter(x, y, marker = "*", s = 120, color = "tab:red", zorder = 5, label = "Minimum")

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(5.6, 4.5), layout="constrained")
    draw_feasible_set(ax)
    ax.set(xlabel="$x_0$", ylabel="$x_1$")
    ax.set_aspect("equal")
    ax.legend()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180)