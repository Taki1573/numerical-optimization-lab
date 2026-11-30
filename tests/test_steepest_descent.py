"""独立的二次函数参照、逐次调用计数及最速下降的预算边界。"""

import json
import math
from pathlib import Path
import unittest

from steepest_descent import solver_settings, steepest_descent


ROOT = Path(__file__).resolve().parents[1]


class Quadratic:
    """计算 q(x) = λ ||x||² / 2，独立记录传入函数的全部调用。"""

    def __init__(self, curvature):
        self.curvature = curvature
        self.objective_inputs = []
        self.gradient_inputs = []

    def objective(self, x):
        self.objective_inputs.append(tuple(x))
        return self.curvature * sum(v * v for v in x) / 2

    def gradient(self, x):
        self.gradient_inputs.append(tuple(x))
        return [self.curvature * v for v in x]


class SteepestDescentTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs" / "experiments.json").read_text())
        self.settings = solver_settings(self.config, "rosenbrock")

    def solve(self, model, x0, gradient="analytic", step="fixed", **changes):
        settings = {**self.settings, **changes}
        result = steepest_descent(model.objective, model.gradient, x0,
                                  gradient_mode=gradient, step_mode=step, settings=settings)
        self.assertEqual(result["nfev"], len(model.objective_inputs))
        self.assertLessEqual(result["nfev"], settings["max_objective_calls"])
        analytic_calls = result["ngev"] if gradient == "analytic" else 0
        self.assertEqual(len(model.gradient_inputs), analytic_calls + result["postcheck_ngev"])
        self.assertEqual(result["nhev"], 0)
        return result

    def test_settings_match_team_configuration(self):
        for name in ("rastrigin", "rosenbrock"):
            actual = solver_settings(self.config, name)
            self.assertEqual(actual["fixed_alpha"], self.config["line_search"]["fixed_alpha"][name])
            for key in ("max_iterations", "max_objective_calls"):
                self.assertEqual(actual[key], self.config["budget_per_run"][key])
            for key in ("armijo", "strong_wolfe"):
                self.assertEqual(actual[key], self.config["line_search"][key])
            self.assertEqual(actual["derivative_experiment"], self.config["derivative_experiment"])
            self.assertEqual(actual["gtol"],
                             self.config["convergence"]["steepest_descent_working_gradient_inf_norm"])
            self.assertEqual(actual["postcheck_gtol"],
                             self.config["convergence"]["common_postcheck_analytic_gradient_inf_norm"])

    def test_fixed_update_and_complete_gradient_counts(self):
        # Central differences are exact on a quadratic (up to roundoff).
        # Forward differences have a known, coordinate-dependent bias λh_i/2.
        x0 = [2.0, -0.5]
        alpha = 0.125
        for mode, calls in (("analytic", 2), ("high", 10), ("low", 6)):
            with self.subTest(mode=mode):
                model = Quadratic(2.0)
                result = self.solve(model, x0, gradient=mode, fixed_alpha=alpha, max_iterations=1)
                gradient = [2*v for v in x0]
                if mode == "low":
                    rel_step = self.settings["derivative_experiment"]["low"]["relative_step"]
                    gradient = [g + rel_step * max(1, abs(v)) for v, g in zip(x0, gradient)]
                if mode != "analytic":
                    rel = self.settings["derivative_experiment"][mode]["relative_step"]
                    probes = []
                    for i, v in enumerate(x0):
                        for sign in ((-1, 1) if mode == "high" else (1,)):
                            candidate = x0.copy()
                            candidate[i] += sign * rel * max(1, abs(v))
                            probes.append(tuple(candidate))
                    self.assertCountEqual(model.objective_inputs[1:len(probes)+1], probes)
                expected = [v - alpha*g for v, g in zip(x0, gradient)]
                self.assertEqual(result["nfev"], calls)
                self.assertEqual(result["ngev"], 2)
                self.assertEqual(result["postcheck_ngev"], 1)
                self.assertEqual(result["nit"], 1)
                self.assertAlmostEqual(result["f_final"], sum(v*v for v in expected), places=8)
                self.assertAlmostEqual(result["grad_inf_final"], 2*max(map(abs, expected)), places=8)
                self.assertEqual(x0, [2.0, -0.5])
                history = result["trajectory"]
                self.assertEqual([r["iteration"] for r in history], [0, 1])
                self.assertEqual(list(history[0]["x"]), x0)
                self.assertAlmostEqual(history[0]["grad_inf"], max(map(abs, gradient)), places=8)
                self.assertEqual(history[1]["alpha"], alpha)
                for measured, want in zip(result["x_final"], expected, strict=True):
                    self.assertAlmostEqual(measured, want, places=8)

    def test_fixed_step_can_increase_objective(self):
        result = self.solve(Quadratic(1), [1.0], fixed_alpha=3.0, max_iterations=1)
        self.assertEqual(list(result["x_final"]), [-2.0])
        self.assertEqual(result["f_final"], 2.0)
        self.assertFalse(result["native_success"])

    def test_initial_stationarity_and_independent_analytic_postcheck(self):
        result = self.solve(Quadratic(2), [0.0])
        self.assertEqual(result["nit"], 0)
        self.assertTrue(result["native_success"])
        self.assertTrue(result["stationary_postcheck"])
        # Forward differencing at -h/2 sees exactly equal q(-h/2) and q(h/2).
        h = self.settings["derivative_experiment"]["low"]["relative_step"]
        result = self.solve(Quadratic(2), [-h / 2], gradient="low")
        self.assertEqual(result["nit"], 0)
        self.assertTrue(result["native_success"])
        self.assertFalse(result["stationary_postcheck"])
        self.assertAlmostEqual(result["grad_inf_final"], h)
        self.assertEqual(result["postcheck_ngev"], 1)

    def test_armijo_rejects_full_step_and_counts_trials(self):
        model = Quadratic(16)
        result = self.solve(model, [1.0], step="armijo", max_iterations=1)
        opts = self.settings["armijo"]
        alpha = opts["initial_alpha"]
        old_f, directional = 8.0, -256.0
        trials = 1
        while 8 * (1 - alpha * 16)**2 > old_f + opts["c1"] * alpha * directional:
            alpha *= opts["shrink_factor"]
            trials += 1
        self.assertGreater(trials, 1)
        self.assertEqual(result["trajectory"][-1]["alpha"], alpha)
        self.assertEqual(result["nfev"], 1 + trials)
        self.assertEqual(result["ngev"], 2)

    def test_strong_wolfe_zoom_and_expand_with_working_gradient(self):
        # q with λ=16 requires α<1; λ=1/32 needs α>1 to meet c2=1/4.
        options = {"c1": 1e-4, "c2": 0.25}
        for lam in (16.0, 1/32):
            for mode in ("analytic", "low", "high"):
                with self.subTest(curvature=lam, gradient=mode):
                    model = Quadratic(lam)
                    result = self.solve(model, [2.0], gradient=mode, step="strong_wolfe",
                                        strong_wolfe=options, max_iterations=1)
                    self.assertEqual(result["nit"], 1, result["stop_reason"])
                    accepted = result["trajectory"][-1]
                    alpha, final = accepted["alpha"], result["x_final"][0]

                    def oracle(v):
                        if mode == "low":
                            rel = self.settings["derivative_experiment"]["low"]["relative_step"]
                            return lam * (v + rel * max(1, abs(v)) / 2)
                        return lam * v

                    d = -oracle(2)
                    self.assertAlmostEqual(final, 2 + alpha*d, places=8)
                    self.assertEqual(alpha < 1, lam == 16)
                    self.assertLessEqual(result["f_final"],
                                         2*lam + options["c1"]*alpha*oracle(2)*d + 1e-12)
                    self.assertLessEqual(abs(oracle(final)*d),
                                         options["c2"]*abs(oracle(2)*d) + 1e-10)

    def test_budget_interrupts_gradient_without_accepting_candidate(self):
        result = self.solve(Quadratic(2), [2.0, -0.5], gradient="high",
                            fixed_alpha=0.125, max_objective_calls=8)
        # Initial f+4 central probes, trial f, only 2/4 trial gradient probes.
        self.assertEqual(result["nfev"], 8)
        self.assertEqual(result["ngev"], 1)
        self.assertEqual(result["nit"], 0)
        self.assertEqual(list(result["x_final"]), [2.0, -0.5])
        self.assertEqual(result["f_final"], 4.25)
        self.assertFalse(result["native_success"])
        self.assertEqual(result["stop_reason"], "objective_budget")

    def test_zero_objective_budget_and_zero_iteration_budget(self):
        for budget, iterations in [(0, 5), (10, 0)]:
            with self.subTest(budget=budget, iterations=iterations):
                result = self.solve(Quadratic(4), [2.0], max_objective_calls=budget,
                                    max_iterations=iterations)
                self.assertEqual(result["nit"], 0)
                self.assertFalse(result["native_success"])
                self.assertEqual(result["stop_reason"], "objective_budget" if budget == 0 else "iteration_budget")
                if budget == 0:
                    self.assertIsNone(result["f_final"])
                else:
                    self.assertEqual(result["f_final"], 8)

    def test_nonfinite_trial_keeps_last_finite_iterate(self):
        def objective(x):
            return x[0] if x[0] >= 0 else math.nan

        result = steepest_descent(objective, lambda x: [1.0], [1.0],
                                  gradient_mode="analytic", step_mode="fixed",
                                  settings={**self.settings, "fixed_alpha": 2.0})
        self.assertEqual(result["nit"], 0)
        self.assertEqual(result["nfev"], 2)
        self.assertEqual(list(result["x_final"]), [1.0])
        self.assertEqual(result["f_final"], 1.0)
        self.assertFalse(result["native_success"])
        self.assertEqual(result["stop_reason"], "nonfinite_value")

    def test_search_recovers_from_overshoot_outside_finite_domain(self):
        # q=8x² for x≥0. Initial α=1 proposes x=-15. After four halvings,
        # α=1/16 reaches the minimizer x=0, satisfying both Wolfe conditions.
        for mode in ("armijo", "strong_wolfe", "fixed"):
            for raises in (False, True):
                with self.subTest(step=mode, raises=raises):
                    model = Quadratic(16)
                    unrestricted = model.objective

                    def objective(x):
                        finite_value = unrestricted(x)
                        if x[0] >= 0:
                            return finite_value
                        if raises:
                            raise OverflowError("trial outside finite domain")
                        return math.inf

                    model.objective = objective
                    result = self.solve(model, [1.0], step=mode, fixed_alpha=1.0)
                    self.assertEqual(model.objective_inputs[1], (-15.0,))
                    if mode == "fixed":
                        self.assertEqual(result["stop_reason"], "nonfinite_value")
                        self.assertEqual(result["nfev"], 2)
                        self.assertEqual(result["ngev"], 1)
                        self.assertEqual(result["nit"], 0)
                        self.assertEqual(list(result["x_final"]), [1.0])
                    else:
                        self.assertTrue(result["native_success"], result["stop_reason"])
                        self.assertTrue(result["stationary_postcheck"])
                        self.assertEqual(result["nfev"], 6)
                        self.assertEqual(result["ngev"], 2)
                        self.assertEqual(result["nit"], 1)
                        self.assertEqual(result["trajectory"][-1]["alpha"], 1/16)
                        self.assertEqual(list(result["x_final"]), [0.0])
                        self.assertEqual(result["f_final"], 0.0)

    def test_search_shrinks_when_only_trial_gradient_is_unavailable(self):
        for mode in ("armijo", "strong_wolfe"):
            with self.subTest(step=mode):
                model = Quadratic(1)

                def gradient(x):
                    finite_grad = model.gradient(x)
                    return [math.nan] if x[0] == 0.0 else finite_grad

                result = steepest_descent(model.objective, gradient, [1.0], gradient_mode="analytic",
                                          step_mode=mode, settings={**self.settings, "max_iterations": 1})
                self.assertEqual(list(result["x_final"]), [0.5])
                self.assertEqual(result["nit"], 1)
                self.assertEqual(result["nfev"], len(model.objective_inputs))
                self.assertEqual(model.gradient_inputs, [(1.0,), (0.0,), (0.5,), (0.5,)])
                self.assertEqual(result["ngev"], 2)  # The NaN gradient is incomplete.
                self.assertEqual(result["postcheck_ngev"], 1)

    def test_no_strong_wolfe_step_on_affine_function(self):
        # An affine objective has constant directional derivative: no α can
        # satisfy strong curvature when c2<1, even though Armijo always holds.
        result = steepest_descent(lambda x: x[0], lambda x: [1.0], [1.0],
                                  gradient_mode="analytic", step_mode="strong_wolfe",
                                  settings=self.settings)
        self.assertEqual(result["nit"], 0)
        self.assertEqual(list(result["x_final"]), [1.0])
        self.assertFalse(result["native_success"])
        self.assertEqual(result["stop_reason"], "line_search_failed")


if __name__ == "__main__":
    unittest.main()
