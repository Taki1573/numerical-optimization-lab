import json
from pathlib import Path
from experiment_records import read_records, append_record

from run_stage2_a import FUNCTIONS
from run_stage2_b import build_record, run_bfgs_case, run_nelder_mead_case, run_trust_exact_case
from benchmarks import rosenbrock_hess, rastrigin_hess
from run_slsqp import run_slsqp_case

ROOT = Path(__file__).resolve().parent


def load_steepest_descent_rows():
    rows = read_records(ROOT / "results" / "stage3-a" / "runs.csv")
    selected = []
    for row in rows:
        if row["method"] == "steepest_descent" and row["start_id"] == "primary" and row["gradient_mode"] == "analytic" and row["step_mode"] == "strong_wolfe":
            selected.append(row)
    return selected

def run_scipy_rows(config):
    methods = [
        ("BFGS", "analytic", "strong_wolfe", run_bfgs_case),
        ("Nelder-Mead", None, None, run_nelder_mead_case),
        ("trust-exact", "analytic", "trust_region", run_trust_exact_case),
    ]
    rows = []
    hessians = {"rosenbrock": rosenbrock_hess, "rastrigin": rastrigin_hess}
    for name, (fun, grad) in FUNCTIONS.items():
        for method, gradient_mode, step_mode, run_case in methods:
            x0 = config["initial_points"][name]["primary"].copy()
            kwargs = {"fun": fun, "grad": grad}
            if method == "trust-exact":
                kwargs["hess"] = hessians[name]
            result, grad_inf, stationary, params = run_case(config, x0, **kwargs)

            row = build_record(
                case_id=f"stage3-b-{name}-{method.lower()}",
                name=name, start_id="primary", x0=x0,
                method= method, gradient_mode=gradient_mode, step_mode=step_mode,
                params=params, result=result, grad_inf=grad_inf,
                stationary_postcheck=stationary,
            )
            rows.append(row)
    return rows

def run_slsqp_rows():
    starts = [
        ("feasible", (0.5, 0.0)),
        ("off_equality", (0.0, 0.0)),
        ("lower_bound", (0.75, -0.5)),
    ]
    rows = []
    for start_id, x0 in starts:
        rows.append(run_slsqp_case(start_id, x0))
    return rows

def main():
    config = json.loads(
        (ROOT / "configs" / "experiments.json").read_text(encoding="utf-8")
    )
    tables = [
        ("runs.csv", load_steepest_descent_rows() + run_scipy_rows(config)),
        ("slsqp.csv", run_slsqp_rows()),
    ]

    output_dir = ROOT / "results" / "stage3-b"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, rows in tables:
        output = output_dir / filename
        output.unlink(missing_ok=True)
        for row in rows:
            append_record(output, row)
        print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()