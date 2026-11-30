import math
import unittest
from unittest.mock import patch

from constrained_model import (
    BOUNDS, bound_slacks, equality, inequalities, max_violation, objective,
)


class TestConstrainedModel(unittest.TestCase):
    def test_objective_at_feasible_point(self):
        self.assertAlmostEqual(objective((0.5, 0)), 6.5)

    def test_constraints_at_feasible_point(self):
        x = (0.5, 0)
        self.assertEqual(inequalities(x), (0.5, 0.75, 0.75))
        self.assertAlmostEqual(equality(x), 0.0)

    def test_constraints_at_violation_point(self):
        x = (0.25, 0.5)
        self.assertEqual(inequalities(x), (-0.25, 0.4375, 1.4375))
        self.assertEqual(max_violation(x), 0.25)

    def test_sign_equality(self):
        for y in (0.1, -0.1):
            self.assertAlmostEqual(equality((0.5, y)), y)
            self.assertAlmostEqual(max_violation((0.5, y)), abs(y))

    def test_BOUNDS(self):
        self.assertEqual(BOUNDS, ((0.0, 1.0), (-0.5, 2.0)))

    def test_individual_box_slacks(self):
        for point, expected in [
            ((-0.125, 0.0), (-0.125, 1.125, 0.5, 2.0)),
            ((1.125, 0.0), (1.125, -0.125, 0.5, 2.0)),
            ((0.5, -0.625), (0.5, 0.5, -0.125, 2.625)),
            ((0.5, 2.125), (0.5, 0.5, 2.625, -0.125)),
        ]:
            with self.subTest(point=point):
                self.assertEqual(bound_slacks(point), expected)

    def test_max_violation_includes_each_bound(self):
        # 原题可行区间严格落在盒内。临时收紧单边，用有理数让被测项单独主导。
        for bounds in [
            ((0.625, 1.0), (-0.5, 2.0)),
            ((0.0, 0.375), (-0.5, 2.0)),
            ((0.0, 1.0), (0.125, 2.0)),
            ((0.0, 1.0), (-0.5, -0.125)),
        ]:
            with self.subTest(bounds=bounds), patch("constrained_model.BOUNDS", bounds):
                self.assertEqual(max_violation((0.5, 0.0)), 0.125)

    def test_max_violation_includes_each_inequality(self):
        # 隔离通常会被等式或其他约束掩盖的违反量，核对三个通道的聚合。
        for i in range(3):
            slacks = [0.75] * 3
            slacks[i] = -0.25
            with self.subTest(i=i), patch("constrained_model.inequalities", return_value=tuple(slacks)):
                self.assertEqual(max_violation((0.5, 0.0)), 0.25)

    def test_reduced_feasible_interval(self):
        # 代入 x₁ = 1 − 2x₀ 后，可行区间为 [1/3, √3 − 1]。
        left, right = 1 / 3, math.sqrt(3) - 1
        for t in (left, 0.5, right):
            self.assertLessEqual(max_violation((t, 1 - 2 * t)), 1e-14)
        for t in (left - 1e-4, right + 1e-4):
            self.assertGreater(max_violation((t, 1 - 2 * t)), 1e-4)

    def test_inputs_and_one_shot_iterators(self):
        for func in (objective, inequalities, equality, bound_slacks, max_violation):
            with self.subTest(func=func):
                self.assertEqual(func(iter([0.5, 0])), func((0.5, 0)))
            for x in ([], [1], [0, 1, 2], [math.nan, 0], [0, math.inf], [-math.inf, 0]):
                with self.subTest(func=func, bad_point=x), self.assertRaises(ValueError):
                    func(x)
