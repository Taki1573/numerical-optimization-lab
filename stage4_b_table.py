from pathlib import Path

from experiment_records import read_records


SOURCE = Path(__file__).resolve().parent / "results/stage3-b/runs.csv"
METHODS = ("steepest_descent", "BFGS", "Nelder-Mead", "trust-exact")
COLUMNS = (
    "method", "f_final", "grad_inf_final", "nit", "nfev",
    "ngev", "nhev", "native_success", "stationary_postcheck",
)


def format_rows(records, function):
    by_method = {}
    for record in records:
        if (
            record["function"] == function
            and record["dimension"] == 10
            and record["start_id"] == "primary"
        ):
            by_method[record["method"]] = record

    rows = []
    for method in METHODS:
        record = by_method[method]
        cells = []
        for column in COLUMNS:
            value = record[column]
            cells.append(str(value))
        rows.append(cells)
    return rows    


def main():
    records = read_records(SOURCE)
    for function in ("rosenbrock", "rastrigin"):
        rows = format_rows(records, function)
        print(f"### {function.capitalize()}\n")
        print("| " + " | ".join(COLUMNS) + " |")
        print("|" + "---|" * len(COLUMNS))
        for cells in rows:
            print("| " + " | ".join(cells) + " |")
        print()


if __name__ == "__main__":
    main()