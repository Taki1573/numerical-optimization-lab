"""成员 A 阶段 4：从正式归档绘制两类控制变量曲线，不重新运行求解器。"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

from experiment_records import read_records
from run_stage2_a import FUNCTIONS, GRADIENTS, STEPS


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/stage3-a"
OUTPUT = ROOT / "results/stage4-a"
LABEL = {"fixed": "Fixed", "armijo": "Armijo", "strong_wolfe": "Strong Wolfe",
         "analytic": "Analytic", "high": "Central difference", "low": "Forward difference"}
STYLES = [("#21568e", "-"), ("#b55419", "--"), ("#228077", ":")]


def draw(runs, history, config, *, compare_steps):
    controls, variants = (GRADIENTS, STEPS) if compare_steps else (STEPS, GRADIENTS)
    title = ("Step rules at fixed gradient" if compare_steps else "Gradients at fixed step rule")
    quantity = "Objective gap  $f-f^*$" if compare_steps else r"Gradient norm  $\|g\|_\infty$"
    tol = config["convergence"]["common_postcheck_analytic_gradient_inf_norm"]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.5), sharey="row")
    fig.subplots_adjust(left=.09, right=.978, bottom=.22, top=.82, wspace=.13, hspace=.36)
    fig.suptitle(title, fontsize=19, y=.98)
    handles = []
    for row, name in enumerate(FUNCTIONS):
        for col, control in enumerate(controls):
            ax = axes[row, col]
            longest = 0
            for variant, (color, style) in zip(variants, STYLES):
                step, gradient = (variant, control) if compare_steps else (control, variant)
                run = runs[name, step, gradient]
                points = history[run["case_id"]]
                nit = [int(p["nit"]) for p in points]
                # 两函数全局最小值均为零；轨迹中的 grad_inf 是工作梯度范数。
                field = "f" if compare_steps else "grad_inf"
                values = [float(p[field]) for p in points]
                line, = ax.plot(nit, values, style, color=color, lw=1.65, marker=".", ms=2.1)
                if row == col == 0:
                    handles.append(line)
                # 菱形使用终点解析梯度复核值，差分运行可与曲线的终点明显不同。
                final = run["f_final"] if compare_steps else run["grad_inf_final"]
                ax.plot(run["nit"], final, "D", mec=color, mfc="none", ms=6, clip_on=False)
                longest = max(longest, nit[-1])
            ax.set_title(f"{name.capitalize()}  /  {LABEL[control]}", fontsize=10.5)
            ax.set_xscale("symlog", linthresh=10)
            tick_set = (0, 5, 10, 20, 40) if longest < 100 else (0, 10, 100, 1000, 10000)
            ticks = [t for t in tick_set if t <= longest]
            ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
            ax.set_yscale("log")
            if compare_steps and name == "rastrigin":
                ax.set_yticks([10, 25, 50, 100])
                ax.yaxis.set_major_formatter(ScalarFormatter())
            if not compare_steps:
                ax.axhline(tol, color="#555b64", lw=1, ls="-.", zorder=0)
            ax.grid(axis="y", alpha=.18)
            ax.spines[["right", "top"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(quantity, fontsize=10)
    fig.legend(handles, [LABEL[v] for v in variants], loc="upper center",
               bbox_to_anchor=(.5, .937), ncol=3, frameon=False)
    fig.text(.5, .157, "Accepted iterations  (linear through 10, logarithmic above 10)", ha="center")
    end = ("Diamonds: final objective gap; both global minima have value 0."
           if compare_steps else f"Diamonds: final analytic norm. Dash-dot: common threshold {tol:g}.")
    fig.text(.09, .102, end, fontsize=9)
    fig.text(.09, .074, "Dots: initial point, first 10 steps, every 100th step and endpoint. "
             "Segments join archived samples.", fontsize=9)
    fig.text(.09, .046, f'{config["dimension"]}D, primary starts.  Config: configs/experiments.json'
             '    |    Data: results/stage3-a/{progress,runs}.csv', fontsize=9)
    fixed, diff = config["line_search"]["fixed_alpha"], config["derivative_experiment"]
    fig.text(.09, .018, f'Fixed steps: Rosenbrock {fixed["rosenbrock"]:g}, Rastrigin {fixed["rastrigin"]:g}.  '
             f'Relative differences: central {diff["high"]["relative_step"]:g}, forward {diff["low"]["relative_step"]:g}.',
             fontsize=9)
    filename = "step_rules.png" if compare_steps else "gradient_modes.png"
    fig.savefig(OUTPUT / filename, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    runs = {(r["function"], r["step_mode"], r["gradient_mode"]): r
            for r in read_records(SOURCE / "runs.csv")}
    history = defaultdict(list)
    with (SOURCE / "progress.csv").open(encoding="utf-8", newline="") as source:
        for point in csv.DictReader(source):
            history[point["case_id"]].append(point)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draw(runs, history, config, compare_steps=True)
    draw(runs, history, config, compare_steps=False)
