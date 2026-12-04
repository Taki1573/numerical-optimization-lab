"""验证阶段 2 入口能正常运行单次算例并写出可回读的 CSV 与轨迹 JSON。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment_records import read_records
from run_stage2_a import ROOT, run_case, write_results


class RunCaseTests(unittest.TestCase):
    def test_run_case_and_write_results_roundtrip(self):
        config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
        row, trace = run_case(config, "single", "rastrigin", "secondary", "strong_wolfe", "analytic", 2)
        self.assertEqual(row["nit"], 2)
        self.assertEqual(len(trace["trajectory"]), 3)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            write_results(out, [(row, trace)])
            rows = read_records(out / "runs.csv")
            saved = json.loads((out / "trajectories.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["case_id"], row["case_id"])
            self.assertEqual(saved["cases"], [trace])


if __name__ == "__main__":
    unittest.main()
