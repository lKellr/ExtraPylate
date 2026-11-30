import numpy as np
from numpy.typing import NDArray
import pytest
from modules.step_control import StepControllerExtrapDummy
from solvers.embedded import *
from solvers.explicit import *
from solvers.implicit import *
from solvers.Extrapolation_Scheme import *


class TestConvergence:
    norm = staticmethod(norm_hairer)

    @pytest.mark.parametrize(
        "scheme, expected_order, additional_kwargs",
        [
            (Euler, 1, {}),
            (Midpoint, 2, {}),
            (Heun, 2, {}),
            (RK4, 4, {}),
            (SSPRK3, 3, {}),
            (SSPRK34, 3, {}),
            (Backwards_Euler, 1, {}),
            (TRBDF2, 2, {}),
        ],
    )
    def test_scheme_sinexp(
        self,
        scheme: Callable,
        expected_order: float,
        additional_kwargs: dict,
    ):
        N_list = 6 * np.array(  # start with 6 steps
            [
                2 ** (k // 2) if k == 1 or k % 2 == 0 else 1.5 * 2 ** (k // 2)
                for k in range(1, 8)
            ]
        )

        def x_dot(t: float, x: NDArray[np.floating]):
            return x * (2.0 - np.sin(t))

        t_max = 1.0
        x0 = np.array([2.0])

        def x_analytic(t: float) -> NDArray[np.floating]:
            return 2 * np.exp(2 * t + np.cos(t) - 1.0)

        errors = np.empty((len(N_list),))
        for i, n_steps in enumerate(N_list):
            h = t_max / n_steps
            time, result, solve_info = scheme(x_dot, x0, t_max, h, **additional_kwargs)
            errors[i] = self.norm(result[-1] - x_analytic(time[-1]))

        conv_orders = np.log(errors[1:] / errors[:-1]) / np.log(
            N_list[:-1] / N_list[1:]
        )
        order_tol = 0.25 * np.log2(
            expected_order + 1
        )  # allow a bit more tolerance for higher orders
        assert (np.abs(conv_orders - expected_order) < order_tol).all(), (
            f"Unexpected convergence rate with p = {conv_orders[np.argmax(np.abs(conv_orders - expected_order))]:.2f}, should be {expected_order}."
        )

    @pytest.mark.parametrize(
        "scheme, expected_order, additional_kwargs, n_starting_x_values, n_starting_f_values",
        [
            (AB2, 2, {}, 2, 2),
            (AB3, 3, {}, 3, 3),
            (PECE, 4, {}, 3, 3),
            (PECE_tol, 4, {}, 3, 3),
            (PEC, 3.5, {}, 3, 3),
            (BDF2, 2, {}, 2, 0),
            (BDF3, 3, {}, 3, 0),
        ]
        + [
            (AB_k, k, {"k": k}, k, k) for k in range(1, 6)
        ]  # only test until k=5, higher orders are complicated as they do not reach asymptotic order before running into machine precision errors
        + [(AM_k, k, {"k": k, "solvertol": 1e-12}, k - 1, k - 2) for k in range(1, 6)],
    )
    def test_scheme_multistep_sinexp(
        self,
        scheme: Callable,
        expected_order: float,
        additional_kwargs: dict,
        n_starting_x_values: int,
        n_starting_f_values: int,
    ):
        n_starting_values = max(n_starting_x_values, n_starting_f_values)
        N_list = (
            12
            * np.array(
                [
                    2 ** (k // 2) if k == 1 or k % 2 == 0 else 1.5 * 2 ** (k // 2)
                    for k in range(
                        1,
                        min(
                            8, 90 // int(expected_order) - 7
                        ),  # min(8, 40 // int(expected_order) - 5)
                    )  # limit N_max for high order schemes, else we reach machine epsilon limits
                ]
            )
        )
        assert len(N_list > 2), "no valid suvbdivisions possible"

        def x_dot(t: float, x: NDArray[np.floating]):
            return x * (2.0 - np.sin(t))

        t_max = 1.0
        x0 = np.array([2.0])

        def x_analytic(t: float) -> NDArray[np.floating]:
            return 2 * np.exp(2 * t + np.cos(t) - 1.0)

        errors = np.empty((len(N_list),))
        for i, n_steps in enumerate(N_list):
            h = t_max / n_steps

            t_start = np.expand_dims(
                np.linspace(
                    0.0,
                    h * (n_starting_values - 1),
                    n_starting_values,
                ),
                1,
            )
            x_start = x_analytic(t_start)
            f_start = x_dot(t_start[:-1], x_start[:-1])
            if n_starting_x_values > 0:
                additional_kwargs["x_start"] = x_start[:n_starting_x_values]
            if n_starting_f_values > 0:
                additional_kwargs["f_start"] = f_start[:n_starting_f_values]
            time, result, solve_info = scheme(x_dot, x0, t_max, h, **additional_kwargs)
            errors[i] = self.norm(result[-1] - x_analytic(time[-1]))

        conv_orders = np.log(errors[1:] / errors[:-1]) / np.log(
            N_list[:-1] / N_list[1:]
        )
        order_tol = 0.25 * np.log2(
            expected_order + 1
        )  # allow a bit more tolerance for higher orders
        assert (np.abs(conv_orders - expected_order) < order_tol).all(), (
            f"Unexpected convergence rate with p = {conv_orders[np.argmax(np.abs(conv_orders - expected_order))]:.2f}, should be {expected_order}. rates: {conv_orders}"
        )

    @pytest.mark.skip(reason="Unreliable test, also not required")
    @pytest.mark.parametrize(
        "scheme, expected_order, additional_kwargs",
        [
            (Backwards_Euler, 1, {}),
            (BDF2, 2, {}),
            (TRBDF2, 2, {}),
            (BDF3, 3, {}),
        ]
        + [(AM_k, k, {"k": k}) for k in range(1, 10)],
    )
    def test_scheme_Dalquist(
        self,
        scheme: Callable,
        expected_order: int,
        additional_kwargs: dict,
    ):
        N_list = 12 * np.array(  # start with 12 steps
            [
                2 ** (k // 2) if k == 1 or k % 2 == 0 else 1.5 * 2 ** (k // 2)
                for k in range(1, 8)
            ]
        )

        x_dot: Callable[[float, NDArray[np.floating]], NDArray[np.floating]] = (
            lambda t, x: -100.0 * x
        )
        jac: Callable[[float, NDArray[np.floating]], NDArray[np.floating]] = (
            lambda t, x: -100.0
        )
        t_max = 1.0
        x0 = np.array([2.0])

        x_analytic: Callable[[float], NDArray[np.floating]] = lambda t: np.exp(
            -100.0 * t
        )
        errors = np.empty((len(N_list),))
        for i, n_steps in enumerate(N_list):
            time, result, solve_info = scheme(
                x_dot, x0, t_max, h=t_max / n_steps, jac_fun=jac, **additional_kwargs
            )
            errors[i] = self.norm(result[-1] - x_analytic(time[-1]))

        conv_orders = np.log(errors[1:] / errors[:-1]) / np.log(
            N_list[:-1] / N_list[1:]
        )

        order_tol = 0.25 * np.log2(
            expected_order + 1
        )  # allow a bit more tolerance for higher orders
        assert (np.abs(conv_orders - expected_order) < order_tol).all(), (
            f"Unexpected convergence rate with p = {conv_orders[np.argmax(np.abs(conv_orders - expected_order))]:.2f}, should be {expected_order}."
        )

    @pytest.mark.skip(
        reason="Unreliable test, will be replaced by better tests in test_result"
    )
    @pytest.mark.parametrize(
        "solver, scheme_k, expected_order, additional_kwargs",
        [
            (EulerExtrapolation, k, k + 1, {}) for k in range(1, 8)
        ]  # precision limit for bigger k's
        + [
            (EulerExtrapolation, k, k + 1, {"substep_seq": "Romberg"})
            for k in [1, 3, 5]
        ]
        + [
            (EulerExtrapolationMass, k, k + 1, {"mass_matrix": np.identity(1)})
            for k in [1, 3, 5]
        ]
        + [
            (ModMidpointExtrapolation, k, 2 * (k + 1), {}) for k in [1, 3, 4]
        ]  # precision limit for bigger k's
        + [
            (ModMidpointExtrapolation, k, 2 * (k + 1), {"use_smoothing": True})
            for k in [1, 3, 4]
        ]
        + [
            (
                ModMidpointExtrapolationMass,
                k,
                2 * (k + 1),
                {"mass_matrix": np.identity(1)},
            )
            for k in [1, 3, 4]
        ]
        + [
            (
                ModMidpointExtrapolationMass,
                k,
                2 * (k + 1),
                {"mass_matrix": np.identity(1), "use_smoothing": True},
            )
            for k in [1, 3, 4]
        ]
        + [
            (ModMidpointExtrapolationRational, k, 2 * (k + 1), {}) for k in [1, 3, 4]
        ]  # order greater than 6 appears unattainable
        + [
            (LimplicitEulerExtrapolation, k, k + 1, {"num_odes": 1}) for k in [1, 3, 5]
        ]  # asymptotic region starts later
        + [
            (LimplicitMidpointExtrapolation, k, 2 * (k + 1), {"num_odes": 1})
            for k in [1, 3, 4]
        ]
        + [
            (
                LimplicitMidpointExtrapolation,
                k,
                2 * k + 1,
                {"num_odes": 1, "use_smoothing": True},
            )
            for k in [1, 3, 4]
        ],
    )
    def test_extrap_scheme(
        self,
        solver: ExtrapolationSolver,
        scheme_k: int,
        expected_order: int,
        additional_kwargs: dict,
    ):
        N_list = np.array([4, 6, 8])

        def x_dot(t: float, x: NDArray[np.floating]) -> NDArray[np.floating]:
            return x * (2.0 - np.sin(t))

        def x_analytic(t: float) -> NDArray[np.floating]:
            return 2 * np.exp(2 * t + np.cos(t) - 1.0)

        t_max = 1.0
        x0 = np.array([2.0])

        errors = np.empty((len(N_list),))
        for i, n_steps in enumerate(N_list):
            solver_extrap = solver(
                ode_fun=x_dot,
                table_size=scheme_k + 1,
                step_controller=StepControllerExtrapDummy(),
                **additional_kwargs,
            )
            time, result, solve_info = solver_extrap.solve(
                x0, t_max, k_initial=scheme_k, h_initial=t_max / n_steps
            )

            errors[i] = self.norm(result[-1] - x_analytic(time[-1]))

        conv_orders = np.log(errors[1:] / errors[:-1]) / np.log(
            N_list[:-1] / N_list[1:]
        )

        order_tol = 0.25 * np.log2(
            expected_order + 1
        )  # allow a bit more tolerance for higher orders
        assert (np.abs(conv_orders - expected_order) < order_tol).all(), (
            f"Unexpected convergence rate with p = {conv_orders[np.argmax(np.abs(conv_orders - expected_order))]:.2f}, should be {expected_order}.\n{errors}\n{solve_info}"
        )
