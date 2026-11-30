import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks import rosenbrock, rosenbrock_grad
from constrained_model import objective
from experiment_records import append_record, constraint_fields, fieldnames, read_records


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "results" / "experiment-template.csv"
CONFIG = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))


class ExperimentRecordTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "records.csv"

    def test_template_is_empty_and_prefix_matches_A(self):
        fields = fieldnames()
        with TEMPLATE.open(encoding="utf-8", newline="") as table:
            self.assertEqual(list(csv.reader(table)), [list(fields)])
        self.assertEqual(list(fields[:-4]), CONFIG["result_fields"])
        self.assertEqual(fields[-4:], ("inequality_slacks", "equality_residual", "bound_slacks", "max_violation"))
        self.assertEqual(read_records(TEMPLATE), [])

    def test_unconstrained_budget_stop_roundtrip(self):
        # 仅在临时文件模拟“读取初值后停止”，检验记录格式，不生成正式优化结果。
        x = CONFIG["initial_points"]["rosenbrock"]["primary"]
        gradient_norm = max(map(abs, rosenbrock_grad(x)))
        row = {
            "case_id": "fixture-A", "function": "rosenbrock", "dimension": len(x),
            "start_id": "primary", "x0": x, "method": "steepest_descent",
            "gradient_mode": "analytic", "step_mode": "fixed",
            "parameters": {"max_iterations": 0, "fixed_alpha": 0.0005},
            "x_final": x, "f_final": rosenbrock(x), "grad_inf_final": gradient_norm,
            "nit": 0, "nfev": 1, "ngev": 1, "nhev": 0,
            "stop_reason": "测试：初值已计算，迭代预算为 0", "native_success": False,
            "stationary_postcheck": gradient_norm <= 1e-6,
        }
        append_record(self.path, row)
        record, = read_records(self.path)
        self.assertEqual({key: record[key] for key in row}, row)
        self.assertTrue(all(record[key] is None for key in fieldnames()[-4:]))
        with self.path.open(encoding="utf-8", newline="") as table:
            raw = next(csv.DictReader(table))
        self.assertEqual(json.loads(raw["parameters"]), row["parameters"])
        self.assertEqual(json.loads(raw["x_final"]), x)

    def test_constrained_point_and_failure_roundtrip(self):
        x = (0.5, 0.0)
        # 使用已验收的模型检查点，暂停在起点；不调用 SLSQP。
        row = {
            "case_id": "fixture-B", "function": "constrained_rosenbrock",
            "dimension": 2, "start_id": "feasible", "x0": list(x), "method": "SLSQP",
            "parameters": {"notes": '逗号, 引号"与换行\n'}, "x_final": list(x),
            "f_final": objective(x), "nit": 0, "stop_reason": "仅验证记录接口",
            **constraint_fields(iter(x)),
        }
        append_record(self.path, row)
        append_record(self.path, {"case_id": "fixture-B-failure", "method": "SLSQP",
                                  "nfev": 0, "stop_reason": "启动失败", "native_success": False})
        good, failed = read_records(self.path)
        self.assertEqual({key: good[key] for key in row}, row)
        self.assertEqual(good["inequality_slacks"], [0.5, 0.75, 0.75])
        self.assertEqual(good["bound_slacks"], [0.5, 0.5, 0.5, 2.0])
        self.assertEqual((good["equality_residual"], good["max_violation"]), (0.0, 0.0))
        self.assertIsNone(good["stationary_postcheck"])
        self.assertIsNone(good["native_success"])
        self.assertIs(failed["native_success"], False)
        self.assertEqual(failed["nfev"], 0)
        for key in ("x_final", "f_final", "grad_inf_final", "ngev", "stationary_postcheck", *fieldnames()[-4:]):
            self.assertIsNone(failed[key])
        for flag in (True, False):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "stationary_postcheck"):
                append_record(self.path, {**row, "stationary_postcheck": flag})
        self.assertEqual(len(read_records(self.path)), 2)

    def test_append_after_header_without_final_newline(self):
        self.path.write_text(TEMPLATE.read_text(encoding="utf-8").rstrip(), encoding="utf-8-sig")
        append_record(self.path, {"case_id": "fixture", "method": "BFGS", "native_success": False})
        row, = read_records(self.path)
        self.assertEqual(row["case_id"], "fixture")
        self.assertIs(row["native_success"], False)

    def test_base_only_input_and_header_drift(self):
        row = {"case_id": "a-old", "method": "BFGS", "parameters": '{"gtol":1e-6}',
               "x0": "[1,2]", "native_success": False}
        with self.path.open("w", encoding="utf-8", newline="") as table:
            writer = csv.DictWriter(table, fieldnames=CONFIG["result_fields"])
            writer.writeheader()
            writer.writerow(row)
        old, = read_records(self.path)
        self.assertEqual(old["parameters"], {"gtol": 1e-6})
        self.assertIs(old["native_success"], False)
        self.assertIsNone(old["bound_slacks"])
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "表头"):
            append_record(self.path, {"case_id": "b", "method": "SLSQP"})
        self.assertEqual(self.path.read_bytes(), original)
        fields = list(fieldnames())
        fields[0], fields[1] = fields[1], fields[0]
        self.path.write_text(",".join(fields) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "表头"):
            read_records(self.path)
        with self.assertRaisesRegex(ValueError, "表头"):
            append_record(self.path, {"case_id": "b", "method": "SLSQP"})


if __name__ == "__main__":
    unittest.main()
