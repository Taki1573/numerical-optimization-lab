"""成员 A 阶段 5：用共同配置重新求解四法对比与 SLSQP 算例。"""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy
import scipy

from experiment_records import append_record
from run_stage2_a import FUNCTIONS, ROOT, run_case
from run_stage3_b import run_scipy_rows, run_slsqp_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/stage5-a")
    directory = parser.parse_args().output_dir
    directory.mkdir(parents=True, exist_ok=True)
    config_file = ROOT / "configs/experiments.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))

    # 保留 B 表中的 case_id 以便逐行比较；两条最速下降基准都从原起点重新求解。
    runs = []
    for name in FUNCTIONS:
        row, _ = run_case(config, "stage3", name, "primary", "strong_wolfe", "analytic")
        runs.append(row)
    runs.extend(run_scipy_rows(config))
    for filename, rows in (("runs.csv", runs), ("slsqp.csv", run_slsqp_rows())):
        path = directory / filename
        path.unlink(missing_ok=True)
        for row in rows:
            append_record(path, row)

    metadata = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }
    (directory / "environment.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
