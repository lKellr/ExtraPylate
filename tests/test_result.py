import numpy as np
from numpy.typing import NDArray
from modules.step_control import StepControllerExtrapDummy, StepControllerExtrapK
import pytest
from solvers.embedded import *
from solvers.explicit import *
from solvers.implicit import *
from solvers.Extrapolation_Scheme import *

np.set_printoptions(precision=20)


class TestResult:
    atol = 1e-12

    @pytest.mark.parametrize(
        "scheme, expected_result, additional_kwargs",
        [
            (Euler, np.array([1.5176659044290977, 2.977254903226454]), {}),
            (Midpoint, np.array([1.5176844871672472, 2.9772274041165048]), {}),
            (Heun, np.array([1.5176844800849316, 2.9772274112298147]), {}),
            (AB2, np.array([1.5176844924745168, 2.9772274070953606]), {}),
            (AB3, np.array([1.5176844941534204, 2.977227393105639]), {}),
            (PECE, np.array([1.5176844938605085, 2.977227393398317]), {}),
            (PECE_tol, np.array([1.5176844938605085, 2.977227393398317]), {}),
            (PEC, np.array([1.5176844938609586, 2.9772273933977043]), {}),
            (RK4, np.array([1.5176844950225017, 2.97722739007441]), {}),
            (SSPRK3, np.array([1.5176844950191086, 2.977227390082689]), {}),
            (SSPRK34, np.array([1.5176844950208044, 2.977227390078549]), {}),
            (Backwards_Euler, np.array([1.517703139758524, 2.977199797748956]), {}),
            (BDF2, np.array([1.5176873241001914, 2.9772232101112146]), {}),
            (TRBDF2, np.array([1.5176844990087082, 2.9772273845315906]), {}),
            (BDF3, np.array([1.5176869063212122, 2.9772238341584223]), {}),
            (AB_k, np.array([1.517682622723628, 2.977230156477312]), {"k": 9}),
            (AM_k, np.array([1.5176844968530951, 2.9772273879339997]), {"k": 9}),
        ],
    )
    def test_scheme_Brusselator(
        self,
        scheme: Callable,
        expected_result: NDArray[np.floating],
        additional_kwargs: dict,
    ):
        n_steps = 10

        def x_dot(t: float, x: NDArray[np.floating]):
            return np.array(
                [1.0 + x[0] * x[0] * x[1] - 4 * x[0], 3 * x[0] - x[0] * x[0] * x[1]],
                dtype=x.dtype,
            )

        x0 = np.array([1.5, 3.0])

        h = 1e-3
        t_max = n_steps * h
        time, result, solve_info = scheme(x_dot, x0, t_max, h, **additional_kwargs)

        assert result[-1] == pytest.approx(expected_result, abs=self.atol), (
            f"Unexpected final result with x = {result[-1]}, should be {expected_result}, error: {result[-1] - expected_result}."
        )

    @pytest.mark.parametrize(
        "solver, ddelta_x_expected, additional_kwargs",
        [
            (
                EulerExtrapolation,
                np.array([0.34767420873381916, -1.0858150304887813]),
                {},
            ),
            (
                EulerExtrapolationMass,
                np.array([0.34767420873381916, -1.0858150304887813]),
                {"mass_matrix": np.identity(2)},
            ),
            (
                ModMidpointExtrapolation,
                np.array(object=[0.20151788390401282, -0.9234829279558048]),
                {},
            ),
            (
                ModMidpointExtrapolationMass,
                np.array(object=[0.20151788390401282, -0.9234829279558048]),
                {"mass_matrix": np.identity(2)},
            ),
            (
                ModMidpointExtrapolation,
                np.array(object=[0.2285771712855878, -0.9474625725219886]),
                {"use_smoothing": True},
            ),
            (
                ModMidpointExtrapolationMass,
                np.array(object=[0.2285771712855878, -0.9474625725219886]),
                {"mass_matrix": np.identity(2), "use_smoothing": True},
            ),
            (
                LimplicitEulerExtrapolation,
                np.array([0.14750806549381376, -0.8498234144061618]),
                {"num_odes": 2},
            ),
            (
                LimplicitMidpointExtrapolation,
                np.array(object=[0.16322346854334252, -0.8596035478025272]),
                {"num_odes": 2},
            ),
            (
                LimplicitMidpointExtrapolation,
                np.array(object=[0.2937113127090858, -1.0001503730710462]),
                {"num_odes": 2, "use_smoothing": True},
            ),
        ],
    )
    def test_extrap_scheme_base_Brusselator(
        self,
        solver: Callable,
        ddelta_x_expected: NDArray[np.floating],
        additional_kwargs: dict,
    ):
        n_steps = 5

        def x_dot(t: float, x: NDArray[np.floating]):
            return np.array(
                [1.0 + x[0] * x[0] * x[1] - 4 * x[0], 3 * x[0] - x[0] * x[0] * x[1]],
                dtype=x.dtype,
            )

        def jac(t: float, x: NDArray[np.floating]):
            return np.array(
                [
                    [2 * x[0] * x[1] - 4.0, x[0] * x[0]],
                    [3.0 - 2 * x[0] * x[1], -x[0] * x[0]],
                ],
                dtype=x.dtype,
            )

        x0 = np.array([2.0, 2.3])
        t0 = 0.25
        t_max = 0.8

        solver_extrap = solver(
            ode_fun=x_dot,
            **additional_kwargs,
        )

        ddelta_x, is_divergent = solver_extrap.base_scheme(
            x0, t0, t_max, n_steps, jac(t0, x0)
        )
        assert ddelta_x == pytest.approx(ddelta_x_expected, abs=self.atol), (
            f"Unexpected final result with ddelta_x = {ddelta_x}, should be {ddelta_x_expected}"
        )
        assert not is_divergent, "erroneous divergence"

    @pytest.mark.parametrize(
        "solver, ddelta_x_expected, additional_kwargs",
        [
            (
                EulerExtrapolationMass,
                np.array([0.28452092320000005, 0.2847799744000001]),
                {},
            ),
            (
                ModMidpointExtrapolationMass,
                np.array([0.2955258112000001, 0.24474327039999993]),
                {},
            ),
            (
                ModMidpointExtrapolationMass,
                np.array([0.277325622528, 0.28546539417600003]),
                {"use_smoothing": True},
            ),
            (
                LimplicitEulerExtrapolation,
                np.array([0.2728060663789195, 0.2807426770081431]),
                {},
            ),
            (
                LimplicitMidpointExtrapolation,
                np.array(object=[0.2780186279821609, 0.2810904019209098]),
                {},
            ),
            (
                LimplicitMidpointExtrapolation,
                np.array(object=[0.2780186279821609, 0.2810904019209098]),
                {"use_smoothing": True},
            ),
        ],
    )
    def test_extrap_scheme_base_mass_heatfem(
        self,
        solver: Callable,
        ddelta_x_expected: NDArray[np.floating],
        additional_kwargs: dict,
    ):
        n_steps = 5

        # linear problem from FEM heat equation problem (1D, single quadratic element, dirichlet left, Neumann right)
        mass_matrix = 1 / 15 * np.array([[16, 2], [2, 4]])
        stiffness_matrix = -1 / 6 * np.array([[16, -8], [-8, 7]])
        source_vec = 1 / 3 * np.array([[4], [1]])

        def x_dot(t: float, x: NDArray[np.floating]):
            return (stiffness_matrix @ x[:, None] + source_vec).squeeze()

        def jac(t: float, x: NDArray[np.floating]):
            return stiffness_matrix

        x0 = np.array([0.0, 0.0])
        t0 = 0.5
        t_max = 0.8

        solver_extrap = solver(
            ode_fun=x_dot,
            mass_matrix=mass_matrix,
            **additional_kwargs,
        )

        ddelta_x, is_divergent = solver_extrap.base_scheme(
            x0, t0, t_max, n_steps, jac(t0, x0)
        )
        assert ddelta_x == pytest.approx(ddelta_x_expected, abs=self.atol), (
            f"Unexpected final result with ddelta_x = {ddelta_x}, should be {ddelta_x_expected}"
        )
        assert not is_divergent, "erroneous divergence"

    @pytest.mark.parametrize(
        "solver, divergence_expected, additional_kwargs",
        [
            (ModMidpointExtrapolation, False, {}),
            (
                ModMidpointExtrapolation,
                True,
                {"use_smoothing": True, "consistency_threshold": 0.75},
            ),
            (
                ModMidpointExtrapolationMass,
                True,
                {
                    "use_smoothing": True,
                    "consistency_threshold": 0.75,
                    "mass_matrix": np.identity(2),
                },
            ),
            (
                LimplicitEulerExtrapolation,
                True,
                {"num_odes": 2},
            ),
            (
                LimplicitMidpointExtrapolation,
                True,
                {"num_odes": 2, "use_smoothing": False},
            ),
            (
                LimplicitMidpointExtrapolation,
                True,
                {
                    "num_odes": 2,
                    "use_smoothing": True,
                    "consistency_threshold": 0.75,
                },
            ),
        ],
    )
    def test_extrap_scheme_base_divergence(
        self,
        solver: Callable,
        divergence_expected: bool,
        additional_kwargs: dict,
    ):
        n_steps = 5

        # rescaled Van der Pol oscillator
        epsilon = 1e-6

        def x_dot(t: float, x: NDArray[np.floating]) -> NDArray[np.floating]:
            return np.array([x[1], ((1 - x[0] ** 2) * x[1] - x[0]) / epsilon])

        t_max = 1.0
        x0: NDArray[Any] = np.array([2.0, 0.0])

        def jac(t: float, x: NDArray[np.floating]):
            return np.array(
                [
                    [0.0, 1.0],
                    [(-2 * x[0] * x[1] - 1.0) / epsilon, (1.0 - x[0] * x[0]) / epsilon],
                ],
                dtype=x.dtype,
            )

        x0 = np.array([1.2, 0.0])
        t0 = 0.0
        t_max = 0.75

        solver_extrap = solver(
            ode_fun=x_dot,
            **additional_kwargs,
        )
        if (
            additional_kwargs.get("use_smoothing", False) is True
        ):  # disable Newton consistency check when the smoothing check is available
            solver_extrap.atol_newton = 1.0

        ddelta_x, is_divergent = solver_extrap.base_scheme(
            x0, t0, t_max, n_steps, jac(t0, x0)
        )
        assert is_divergent == divergence_expected, (
            f"erroneous {'non-' if divergence_expected else ''}divergence"
        )

    @pytest.mark.parametrize(
        "solver, k_target, substep_seq, expected_error_ratios, expected_result, additional_kwargs",
        [
            (
                EulerExtrapolation,
                10,
                "harmonic",
                np.array(
                    [
                        7.6911115494555634e03,
                        2.1355869560848964e03,
                        1.2316580348259290e03,
                        2.5535544435790635e02,
                        1.1262406190763157e02,
                        4.1603120502032851e01,
                        2.6306698867825875e00,
                        4.0581203613225361e00,
                        8.3775789745268725e-01,
                        6.2908131143034493e-02,
                    ]
                ),
                np.array([2.427327970109183, 1.5674871317497703]),
                {},
            ),
            (
                EulerExtrapolation,
                10,
                "Romberg",
                np.array(
                    [
                        7.6911115494555634e03,
                        1.9112500352158299e03,
                        3.4544382123640361e02,
                        4.6247994896180046e01,
                        4.8616133097297554e-01,
                        5.2767411660482655e-02,
                        1.0663558664699730e-03,
                        4.7717672313775777e-06,
                        5.8634725912700717e-09,
                        5.2456479905140539e-11,
                    ]
                ),
                np.array([2.4273477125781437, 1.5674711026449137]),
                {},
            ),
            (
                EulerExtrapolation,
                10,
                "Bulirsch",
                np.array(
                    [
                        7.6911115494555634e03,
                        2.1355869560848964e03,
                        1.2316580348259290e03,
                        2.3097421409648564e02,
                        5.6852769207114960e01,
                        1.5436453868816727e01,
                        6.4380480476401980e-01,
                        1.2398166579487233e-01,
                        1.4934292025228904e-02,
                        5.5033374026995988e-04,
                    ]
                ),
                np.array([2.427347719551603, 1.5674711005218198]),
                {},
            ),
            (
                ModMidpointExtrapolationRational,
                10,
                "Bulirsch_even",
                np.array(
                    [
                        1.4945177584639800e03,
                        2.3264533514150131e01,
                        8.8191586926808530e-01,
                        3.7771465893703124e-03,
                        1.1430877235319691e-04,
                        3.6095461251847153e-08,
                        1.8701615624018972e-10,
                        0.0000000000000000e00,
                        0.0000000000000000e00,
                        0.0,
                    ]
                ),
                np.array([2.427347712588936, 1.567471102635822]),
                {},
            ),
        ],
    )
    def test_extrap_process_Brusselator(
        self,
        solver: Callable,
        k_target: int,
        substep_seq: Literal[
            "harmonic",
            "harmonic_even",
            "Romberg",
            "Romberg_even",
            "Bulirsch",
            "Bulirsch_even",
            "harmonic2",
            "fours",
            "SODEX",
        ],
        expected_error_ratios: NDArray[np.floating],
        expected_result: NDArray[np.floating],
        additional_kwargs: dict,
    ):
        def x_dot(t: float, x: NDArray[np.floating]):
            return np.array(
                [1.0 + x[0] * x[0] * x[1] - 4 * x[0], 3 * x[0] - x[0] * x[0] * x[1]],
                dtype=x.dtype,
            )

        x0 = np.array([1.5, 3.0])
        t0 = 0.0
        t_max = 0.5

        solver_extrap = solver(
            ode_fun=x_dot,
            table_size=12,
            step_controller=StepControllerExtrapDummy(),
            substep_seq=substep_seq,
            **additional_kwargs,
        )

        new_solution, state, k_final, error_ratios, step_info = (
            solver_extrap.extrapolation_step(
                t_curr=t0,
                x_curr=x0,
                k_target=k_target,
                step_size=t_max - t0,
            )
        )
        assert state == "accepted", f"State = {state}"
        assert k_final == k_target, f"wrong k_final {k_final} != {k_target}"
        assert error_ratios.size == 11, (
            f"unexpected size of error_ratios {error_ratios.size}, should be 11"
        )
        assert error_ratios[:k_target] == pytest.approx(
            expected_error_ratios, abs=self.atol
        ), (
            f"Unexpected error ratio with e = {error_ratios[:k_target]}, should be {expected_error_ratios}, error: {error_ratios[:k_target] - expected_error_ratios}."
        )
        assert new_solution == pytest.approx(expected_result, abs=self.atol), (
            f"Unexpected final result with x = {new_solution}, should be {expected_result}, error: {new_solution - expected_result}."
        )

    def test_extrap_solve_Brusselator(
        self,
    ):
        def x_dot(t: float, x: NDArray[np.floating]):
            return np.array(
                [1.0 + x[0] * x[0] * x[1] - 4 * x[0], 3 * x[0] - x[0] * x[0] * x[1]],
                dtype=x.dtype,
            )

        x0 = np.array([1.5, 3.0])
        t0 = 0.5
        t_max = 1.5
        h0 = 0.15

        n_steps = int(np.ceil((t_max - t0) / h0))

        solver_extrap = EulerExtrapolation(
            ode_fun=x_dot,
            table_size=8,
            step_controller=StepControllerExtrapK(pre_check_window=0),
            substep_seq="harmonic",
        )

        time, result, solve_info = solver_extrap.solve(
            x0=x0,
            t0=t0,
            t_max=t_max,
            h_initial=h0,
            k_initial=solver_extrap.table_size - 1,
        )
        assert time[0] == t0, "initial result time not matching t0"
        assert time[-1] == t_max, "final result time not matching t_max"
        assert time[1] - time[0] == pytest.approx(h0, abs=1e-12), (
            "initial step size not matching specified one"
        )
        assert (result[0] == x0).all(), "initial result entry not matching x0"
        assert len(time) == n_steps + 1, "wrong length of time vector"
        assert len(time) == len(result), "length of time and results do not match"
        assert solve_info["local_orders"] == [6] + [solver_extrap.table_size + 1] * (
            n_steps - 2
        ) + [6], (
            "wrong k selected"
        )  # first step and last steps allows ideal order selection. In between we use k = table_size-1
        assert result[-1] == pytest.approx(
            np.array([1.9687306510183473, 1.3872252671146696]), abs=self.atol
        ), "unexpected final result"
