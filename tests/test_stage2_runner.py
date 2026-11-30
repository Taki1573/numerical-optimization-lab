"""运行入口在无效试探梯度和文件写入失败后应保留可用的实验结果。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from run_stage2_a import FUNCTIONS, ROOT, publish_pair, run_case


class RunCaseTests(unittest.TestCase):
    def test_completed_gradient_count_omits_invalid_trial(self):
        config = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
        config["initial_points"]["rosenbrock"]["primary"] = [1.0]

        def jac(x):
            return [x[0] if x[0] != 0 else float("nan")]

        with patch.dict(FUNCTIONS, {"rosenbrock": (lambda x: x[0]**2 / 2, jac)}):
            row, trace = run_case(config, "single", "rosenbrock", "primary", "strong_wolfe", "analytic", 1)
        self.assertEqual(row["x_final"], [0.5])
        self.assertEqual((row["nfev"], row["ngev"], trace["postcheck_ngev"]), (3, 2, 1))

    def test_second_file_failure_restores_previous_pair(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            staged = root / "staged"
            staged.mkdir()
            for name in ("runs.csv", "trajectories.json"):
                (root / name).write_text("previous", encoding="utf-8")
            csv = staged / "runs.csv"
            csv.write_text("new", encoding="utf-8")
            # 缺失的新 JSON 让第二次替换失败，此时旧 CSV 必须恢复。
            with self.assertRaises(FileNotFoundError):
                publish_pair(csv, staged / "trajectories.json", root)
            for name in ("runs.csv", "trajectories.json"):
                self.assertEqual((root / name).read_text(encoding="utf-8"), "previous")
            self.assertFalse((root / ".stage2-a-publishing").exists())
