from functools import partial
import logging
from abc import ABC, abstractmethod
import multiprocessing
from typing import (
    Any,
    Callable,
    Literal,
    NamedTuple,
)

import numpy as np
from numpy.typing import DTypeLike, NDArray
from scipy.linalg import lu_factor, lu_solve

from modules.helpers import numerical_jacobian_t
from modules.step_control import (
    StepControllerExtrap,
    StepControllerExtrapKH_HW,
    contr_ext_state_type,
)
from modules.tolerance import ToleranceCalculator

logger = logging.getLogger(__name__)


class ImplicitRelCosts(NamedTuple):
    rel_jac_cost: float = 2.0
    rel_lu_cost: float = 1.0
    rel_backsub_cost: float = 0.0
    norm_cost: float = 0.5


def get_seq_from_str(seq_name: str, table_size: int):
    if seq_name == "harmonic":
        substep_seq = np.array(range(1, table_size + 1), dtype=int)
    elif seq_name == "harmonic_even":
        substep_seq = 2 * np.array(range(1, table_size + 1), dtype=int)
    elif seq_name == "Romberg":
        substep_seq = np.array([2**i for i in range(table_size)], dtype=int)
    elif seq_name == "Romberg_even":
        substep_seq = 2 * np.array([2**i for i in range(table_size)], dtype=int)
    elif seq_name == "Bulirsch":
        substep_seq = np.array(
            [
                2 ** (k // 2) if k % 2 == 0 else 1.5 * 2 ** (k // 2)
                for k in range(1, table_size + 1)
            ],
            dtype=int,
        )
    elif seq_name == "Bulirsch_even":
        substep_seq = 2 * np.array(
            [
                2 ** (k // 2) if k % 2 == 0 else 1.5 * 2 ** (k // 2)
                for k in range(1, table_size + 1)
            ],
            dtype=int,
        )
    elif seq_name == "harmonic2":
        substep_seq = np.array(range(2, table_size + 2), dtype=int)
    elif (
        seq_name == "fours"
    ):  # this sequence would allow for dense output, form Numerical Recipes
        substep_seq = np.array(range(2, 4 * table_size, 4), dtype=int)
    elif seq_name == "SODEX":
        # according to Bader&Deulfhard1983, the ratio of subsequent entries must be greater
        # than 7/5 (empirical value) and they should all be even (+ a stronger restriction n_i = 2*(2*i+1))
        alpha = 5 / 7
        n_list = [2]
        j = 1
        while len(n_list) < table_size:
            candidate = 4 * j + 2
            if n_list[-1] / candidate <= alpha:
                n_list.append(candidate)
            j += 1
        substep_seq = np.array(object=n_list, dtype=int)
    else:
        raise ValueError(f"step sequence of type {seq_name} is not available.")

    return substep_seq


class ExtrapolationSolver(ABC):
    """
    Base class from which concrete extrapolation schemes can be implemented by providing a suitable base scheme.
    Additionally, child classes must initialize the controller
    """

    # these will be initialized in _init_implicit()
    mass_matrix: NDArray[np.floating]
    implicit_rel_costs: ImplicitRelCosts
    jac_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]]

    def __init__(
        self,
        ode_fun: Callable[
            [float, NDArray[np.floating]], NDArray[np.floating]
        ],  # TODO: does this have to be set here?
        substep_seq: (
            NDArray[np.integer]
            | list[int]
            | Literal[
                "harmonic",
                "harmonic_even",
                "Romberg",
                "Romberg_even",
                "Bulirsch",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ),
        is_symmetric: bool,
        table_size: int,
        step_controller: StepControllerExtrap,
        tol_calc: ToleranceCalculator,
        dtype: DTypeLike = np.double,
    ):
        if isinstance(substep_seq, str):
            substep_seq = get_seq_from_str(substep_seq, table_size)
        elif hasattr(substep_seq, "__len__") and all(
            isinstance(item, int) or isinstance(item, np.integer)
            for item in substep_seq
        ):
            assert len(substep_seq) >= table_size, (
                f"substep_sequence must contain at least as many entries as the table size k={table_size}, current size: {len(substep_seq)}"
            )
            substep_seq = np.array(substep_seq, dtype=int)

        else:
            raise ValueError(f"step sequence of type {substep_seq} is not available.")

        self.substep_seq = substep_seq
        self.is_symmetric = is_symmetric
        self.order_exponent = 2 if is_symmetric else 1
        self.table_size: int = table_size
        self.dtype = dtype

        assert all(
            [
                self.get_local_order(k + 1) > self.get_local_order(k)
                for k in range(self.table_size)
            ]
        ), "Local order must increase."

        if is_symmetric:
            assert all(
                [
                    self.get_local_order(k + 1) - self.get_local_order(k) == 2
                    for k in range(self.table_size)
                ]
            ), "Symmetric schemes should have local orders proportional to 2k."

        # not all entries are needed, only the lower? triangular part and only beginning from j=1, but i cant index a list, so this has to be a padded array
        self.coeffs_Aitken = np.array(
            [
                [
                    (
                        (
                            1.0
                            / (
                                (self.substep_seq[k] / self.substep_seq[k - j])
                                ** self.order_exponent
                                - 1.0
                            )
                        )
                        if j <= k
                        else None  # will be cast to NaN
                    )
                    for j in range(1, table_size)
                ]
                for k in range(1, table_size)
            ],
            dtype,
        )
        self.n_fevals = np.cumsum(
            [self._fevals_per_base_solve(n_ss) for n_ss in self.substep_seq], dtype=int
        )  # cached for solve_info

        self.impl_base_scheme = False

        self.step_controller = step_controller
        self.tol_calc = tol_calc

        self.ode_fun = ode_fun

    def _init_implicit(
        self,
        num_odes: int,
        require_jacobian: bool,
        jac_fun: (
            Callable[[float, NDArray[np.floating]], NDArray[np.floating]] | None
        ) = None,
        mass_matrix: NDArray[np.floating] | None = None,
        implicit_rel_costs: ImplicitRelCosts | None = None,
    ):
        if implicit_rel_costs is None:
            self.implicit_rel_costs = ImplicitRelCosts()
        else:
            self.implicit_rel_costs = implicit_rel_costs

        self.impl_base_scheme = require_jacobian
        if jac_fun is None and self.impl_base_scheme:
            self.jac_fun = lambda t, x: numerical_jacobian_t(
                t,
                x,
                self.ode_fun,
                delta=1e-9,
            )
            if implicit_rel_costs is None:
                self.implicit_rel_costs = ImplicitRelCosts(rel_jac_cost=num_odes + 1)
        elif self.impl_base_scheme:
            assert jac_fun is not None
            self.jac_fun = jac_fun

        if mass_matrix is None:
            self.mass_matrix = np.identity(num_odes, dtype=self.dtype)
        else:
            mm_shape = mass_matrix.shape
            assert (
                len(mm_shape) == 2
                and (mm_shape[0] == mm_shape[1])
                and (mm_shape[0] == num_odes)
            ), "mass matrix must be square and dimensions must match num_odes"
            self.mass_matrix = mass_matrix

    def fill_extrapolation_table(
        self,
        T_fine_first_order: NDArray[np.floating],
        T_table_k: NDArray[np.floating],
        k: int,
    ) -> None:
        """Increases the accuracy of the estimate for x0 by one order in the stepsize with the help of Richardson extrapolation.
        For this, the number of steps has to be increased over the previous order. Approximations of all orders lower than the target order are computed with this number of steps.
        The function fills a table of the computed approximations to reuse in the next order-increasing step.
        """
        T_extrap = T_fine_first_order

        # perform repeated Richardson extrapolation until the target order has been reached,
        # T_table_k starts with lower resolution approximations from a previous extrapolation
        # step and is progressively filled with extrapolated values (and the low order solver result)
        for j in range(0, k):
            # extraction from array for readability:
            T_coarselow = T_table_k[j]
            T_finelow = T_extrap

            T_extrap = (
                T_finelow + (T_finelow - T_coarselow) * self.coeffs_Aitken[k - 1, j]
            )
            T_table_k[j] = T_finelow
        T_table_k[k] = T_extrap

    def extrapolation_step(
        self,
        t_curr: float,
        x_curr: NDArray[np.floating],
        k_target: int,
        step_size: float,
        allow_early_check: bool = False,
    ) -> tuple[NDArray[np.floating], contr_ext_state_type, int, dict[str, Any]]:
        """Performs an extrapolation step of x0 until t + step_size"""
        error: NDArray[np.floating] = np.empty_like(x_curr)

        step_info: dict[str, Any] = dict(
            stop_reason="continue",
            n_feval=0,
            n_jaceval=0,
            n_lu=0,
            local_error=np.nan,
            local_order=-1,
        )
        # calculate initial jacobian, will be reused at the start of each extrapolation step
        jac0 = None
        if self.impl_base_scheme:  # TODO: recompute only if theta is above some tolerance, reuse if it is a retry!
            jac0 = self.jac_fun(t_curr, x_curr)

        # this is allocated with max size, alternative would be to extend the size each loop iteration, not sure if this would be smart in terms of repeated allocation performance cost
        T_table_k = np.empty((self.table_size, x_curr.shape[0]), self.dtype)
        T_table_k[0], is_diverging = self.base_scheme(
            x_curr,
            t_curr,
            t_max=t_curr + step_size,
            n_steps=self.substep_seq[0],
            jac0=jac0,
        )

        state: contr_ext_state_type = "continue" if not is_diverging else "divergence"
        k_curr = 0
        while state == "continue":
            k_curr += 1
            # Basic operations: compute with more steps, then fill row in tableau
            T_fine_base_order, is_diverging = self.base_scheme(
                x_curr,
                t_curr,
                t_max=t_curr + step_size,
                n_steps=self.substep_seq[k_curr],
                jac0=jac0,
            )
            if is_diverging:  # early exit: we don't have to calculate the next result and check the error if we are already diverging
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"Early exit in stage {k_curr} due to divergence in the solver"
                    )
                state = "divergence"
                break

            # last_table_diag= T_table_k[k_curr-1] # needs to be cached for advanced error computation
            self.fill_extrapolation_table(T_fine_base_order, T_table_k, k_curr)
            x_pred = x_curr + T_table_k[k_curr]

            error = T_table_k[k_curr - 1] - T_table_k[k_curr]  # subdiagonal
            # error_d = np.abs(last_table_diag - T_table_k[k_curr]) # diagonal
            # error_de = np.abs(last_table_diag - T_table_k[k_curr])/self.step_controller.err_reduction_at_step[k_curr-1] # diagonal-extrapolated

            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"Stage reached: {k_curr}, error: {error}")

            # exit conditions
            error_ratio = self.tol_calc.get_scaled_error_norm(
                error, np.maximum(np.abs(x_curr), np.abs(x_pred))
            )
            state = self.step_controller.evaluate_step(
                error_ratio,
                k_curr,
                k_target,
                allow_early_check,
            )

        step_info["stop_reason"] = state
        step_info["n_feval"] = self.n_fevals[k_curr]
        step_info["n_lu"] = self.impl_base_scheme * (
            k_curr + 1
        )  # When a Jacobian is present, i also perform a LU factorization
        step_info["n_jaceval"] = 1 * self.impl_base_scheme
        step_info["local_error"] = error
        step_info["local_order"] = self.get_local_order(k_curr + (not is_diverging))

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Finished step\n"
                + "\n".join([f"{k}: {v}" for k, v in step_info.items()])
                + "\n"
            )

        return (
            x_curr + T_table_k[k_curr],
            state,
            k_curr,
            step_info,
        )

    def extrapolation_step_parallel(
        self,
        t_curr: float,
        x_curr: NDArray[np.floating],
        k_target: int,
        step_size: float,
        allow_early_check: bool = False,
    ) -> tuple[NDArray[np.floating], contr_ext_state_type, int, dict[str, Any]]:
        """Performs an extrapolation step of x0 until t + step_size"""
        error: NDArray[np.floating] = np.empty_like(x_curr)

        step_info: dict[str, Any] = dict(
            stop_reason="continue",
            n_feval=0,
            n_jaceval=0,
            n_lu=0,
            local_error=np.nan,
            local_order=-1,
        )
        # calculate initial jacobian, will be reused at the start of each extrapolation step
        jac0 = None
        if self.impl_base_scheme:  # TODO: recompute only if theta is above some tolerance, reuse if it is a retry!
            jac0 = self.jac_fun(t_curr, x_curr)

        # this is allocated with max size, alternative would be to extend the size each loop iteration, not sure if this would be smart in terms of repeated allocation performance cost

        with multiprocessing.Pool(n_processes) as p:
            p_results = p.map(
                partial(
                    self.base_scheme,
                    x0=x_curr,
                    t0=t_curr,
                    t_max=t_curr + step_size,
                    jac0=jac0,
                ),
                self.substep_seq[:k_target],  # TODO: distribute the work better
            )
        T_table_k = np.empty((self.table_size, x_curr.shape[0]))
        for k, (T_coarse_k, is_diverging) in enumerate(p_results):
            if is_diverging:  # early exit: we don't have to calculate the next result and check the error if we are already diverging
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        f"Early exit in stage {k} due to divergence in the solver"
                    )
                state = "divergence"  # TODO: break properly out of oute rloop
                break
            T_table_k[k] = T_coarse_k

        # last_table_diag= T_table_k[k_curr-1] # needs to be cached for advanced error computation
        error_ratios= np.empty((self.table_size-1,)) # required to monitor for divergence
        x_ref = np.maximum(np.abs(x_curr), np.abs(x_pred))

        for k_col in range(k_target - 1):
            for k_row in range(k_target - k_col):
                T_table_k[
                    k_row
                ] = (  # fill from start, keep old values at end (one of them will be used for error calculation)
                    T_table_k[k_row + 1]
                    + (T_table_k[k_row + 1] - T_table_k[k_row])
                    * self.coeffs_Aitken[k_col, k_row]
                )
            error_ratios[k_col] = self.tol_calc.get_scaled_error_norm(T_table_k[0] - T_table_k[1], x_ref)
        x_pred = x_curr + T_table_k[0]

        # TODO: if(np.any(error_ratios[1:] > error_ratios[:-1]): state = "divergence"

        state = self.step_controller.evaluate_step(
            error_ratios[-1],
            k_target,
            k_target,
            allow_early_check,
        )

        step_info["stop_reason"] = state
        step_info["n_feval"] = self.n_fevals[k_curr]
        step_info["n_lu"] = self.impl_base_scheme * (
            k_target + 1
        )  # When a Jacobian is present, i also perform a LU factorization
        step_info["n_jaceval"] = 1 * self.impl_base_scheme
        step_info["local_error"] = error
        step_info["local_order"] = self.get_local_order(k_curr + (not is_diverging))

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Finished step\n"
                + "\n".join([f"{k}: {v}" for k, v in step_info.items()])
                + "\n"
            )

        return (
            x_pred,
            state,
            k_curr,
            step_info,
        )

    def solve(
        self,
        x0: NDArray[np.floating],
        t_max: float,
        t0: float = 0,
        k_initial: int | None = None,
        h_initial: float | None = None,
        log_period: float | None = None,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating], dict[str, Any]]:
        """Solve the ODE with initial condition x0 from time t0 to t_max. If initial step size and order are not specified, heuristics provided by the step controller are used"""

        solve_info: dict[str, Any] = dict(
            n_steps=0,
            n_feval=0,
            n_jaceval=0,
            n_lu=0,  # initial one for implicit ODEs is not counted
            n_restarts=0,
            local_errors=[],
            local_orders=[],
            h_min=[],
        )
        k_target: int
        step: float

        if k_initial is None:
            k_target_ideal = (
                self.tol_calc.get_initial_ktarget_sym()
                if self.is_symmetric
                else self.tol_calc.get_initial_ktarget()
            )
            k_target = max(
                self.step_controller.k_min,
                min(self.step_controller.k_max, k_target_ideal),
            )
        else:
            k_target = k_initial

        if h_initial is None:
            step = self.tol_calc.get_initial_stepHW(
                self.ode_fun, x0, t0=t0, p=self.get_local_order(k_target)
            )
        else:
            step = h_initial

        assert step > 0, f"invalid initial step size {step}"
        assert (
            k_target >= self.step_controller.k_min
            and k_target <= self.step_controller.k_max
        ), f"invalid initial target order {k_target}"

        if log_period is None:
            log_period = step / (t_max - t0) * 50

        logger.info("Beginning solve.")

        time = [t0]
        solution = [x0.astype(self.dtype)]

        allow_early_check = True  # allow quick order variation for first and last steps when target order is not optimal
        current_time = t0
        t_last_log = t0
        while current_time < t_max:
            if (
                current_time + step > t_max
            ):  # shorten h if we would go further than necessary
                step = t_max - current_time
                allow_early_check = True  # order predicted from last step will be suboptimal, allowing early
                # checking fixes it partially (for a shorter step we will converge earlier than predicted)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"Starting step at time {current_time:.3f} of {t_max} with k_target = {k_target}, h = {step:.2E}"
                )

            # do step
            new_solution, state, k_final, step_info = self.extrapolation_step(
                current_time,
                solution[-1],
                k_target,
                step,
                allow_early_check,
            )
            # reset full order variation
            if allow_early_check:
                allow_early_check = False
            if (
                state == "divergence"
            ):  # smaller step sizes might lead to earlier convergence, therefore we should check earlier
                allow_early_check = True

            # update info
            solve_info["n_steps"] += 1
            solve_info["n_feval"] += step_info["n_feval"]
            solve_info["n_jaceval"] += step_info["n_jaceval"]
            solve_info["n_lu"] += step_info["n_lu"]

            # check for acceptance
            if state == "accepted":
                # save solution
                current_time += step
                solution.append(new_solution)
                time.append(current_time)
                solve_info["local_errors"].append(
                    self.tol_calc.norm(step_info["local_error"])
                )
                solve_info["local_orders"].append(step_info["local_order"])
                solve_info["h_min"].append(step / self.substep_seq[k_final])
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Accepted step, continuing.")
            else:
                solve_info["n_restarts"] += 1
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Rejected step, restarting.")
            # finding parameters for the next step
            k_target, next_step_multiplier = (
                self.step_controller.get_next_step_parameters(k_final, k_target, state)
            )
            step *= next_step_multiplier

            if current_time >= t_last_log + log_period:
                logger.info(
                    f"Current time {current_time:.3f} of {t_max}.\n steps = {solve_info['n_steps']}, restarts = {solve_info['n_restarts']}, target stages: {k_target}"
                )
                t_last_log = current_time

        # finished
        logger.info(
            "Finished\n"
            + "\n".join(
                [f"{k}: {v}" for k, v in solve_info.items() if not isinstance(v, list)]
            )
            + "\n"
        )

        return np.array(time, self.dtype), np.array(solution, self.dtype), solve_info

    def _fevals_per_base_solve(self, n_substeps: int) -> int:
        return n_substeps

    @abstractmethod
    def get_local_order(self, k: int) -> int:
        raise NotImplementedError()

    @abstractmethod
    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None,
    ) -> tuple[NDArray[np.floating], bool]:
        raise NotImplementedError()


class EulerExtrapolation(ExtrapolationSolver):
    """Extrapolation with Euler's method as the underlying scheme. With default config similar to the EULEX code of Deuflhard1983 and Hairer1992"""

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        table_size: int = 10,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic",
                "harmonic_even",
                "Romberg",
                "Romberg_even",
                "Bulirsch",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "harmonic",
        dtype: DTypeLike = np.double,
    ):

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=False,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )
        total_feval_cost_for_k = np.cumsum(self.substep_seq * 1.0, dtype=self.dtype) % TODO: this has to be adjusted
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

    def get_local_order(self, k: int) -> int:
        return k + 1

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None = None,
    ) -> tuple[NDArray[np.floating], bool]:
        """Forward Euler scheme"""
        delta_t = (t_max - t0) / n_steps

        ddelta_x = delta_t * self.ode_fun(t0, x0)
        t_n = t0 + delta_t
        for _ in range(1, n_steps):
            ddelta_x += delta_t * self.ode_fun(t_n, x0 + ddelta_x)
            t_n += delta_t
        return ddelta_x, False


class EulerExtrapolationMass(ExtrapolationSolver):
    """Extrapolation with Euler's method as the underlying scheme. With default config similar to the EULEX code of Deuflhard1983 and Hairer1992.
    This version allows for the specification of a mass matrix for solving implicit ODEs
    """

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        mass_matrix: NDArray[np.floating],
        table_size: int = 10,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic",
                "harmonic_even",
                "Romberg",
                "Romberg_even",
                "Bulirsch",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "harmonic",
        implicit_rel_costs: ImplicitRelCosts | None = None,
        dtype: DTypeLike = np.double,
    ):

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=False,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )
        self._init_implicit(
            num_odes=mass_matrix.shape[0],
            require_jacobian=False,
            mass_matrix=mass_matrix,
            implicit_rel_costs=implicit_rel_costs,
        )
        total_feval_cost_for_k = np.cumsum(
            self.substep_seq * (1.0 + self.implicit_rel_costs.rel_backsub_cost),
            dtype=self.dtype,
        )
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

        self.lu_and_piv_mass = lu_factor(mass_matrix)

    def get_local_order(self, k: int) -> int:
        return k + 1

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None = None,
    ) -> tuple[NDArray[np.floating], bool]:
        """Forward Euler scheme"""
        delta_t = (t_max - t0) / n_steps

        ddelta_x = lu_solve(
            self.lu_and_piv_mass,
            delta_t * self.ode_fun(t0, x0),
            overwrite_b=True,
            check_finite=False,
        )
        t_n = t0 + delta_t

        for _ in range(1, n_steps):
            ddelta_x += lu_solve(
                self.lu_and_piv_mass,
                delta_t * self.ode_fun(t_n, x0 + ddelta_x),
                overwrite_b=True,
                check_finite=False,
            )
            t_n += delta_t
        return ddelta_x, False


class ModMidpointExtrapolation(ExtrapolationSolver):
    """This extrapolation method is based around the modified midpoint method. As it is symmetric, the order increases by a factor of 2 in each extrapolation step.
    For this, the "harmonic", "Romberg" and "Bulirsch" substep sequences are made even by doubling each entry.
    With default config similar to the ODEX code of Hairer1992 or DIFEX1 of Deuflhard1983. Also similar to the Bulirsch-Stoer method but without rational extrapolation.
    """

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        table_size: int = 10,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        use_smoothing: bool = False,
        consistency_threshold: float = 0.75,
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic_even",
                "Romberg_even",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "harmonic_even",
        dtype: DTypeLike = np.double,
    ):
        self.use_smoothing = use_smoothing

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=True,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )

        if not (self.substep_seq % 2 == 0).all():
            logger.warning(
                "Order reduction due to uneven step sequence. Provided orders and control might not work."
            )
            assert self.use_smoothing or (self.substep_seq % 2 == 1).all(), (
                "Step sequence is neither odd, nor uses smoothing. Extrapolation will not be succesfull"
            )

        # required for consistency checks
        self.norm = self.tol_calc.norm
        self.atol_consistency = 10.0 * np.finfo(self.dtype).eps
        self.rtol_consistency = consistency_threshold

        total_feval_cost_for_k = np.cumsum(
            (self.substep_seq + self.use_smoothing) * 1.0, dtype=self.dtype
        )
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

    def get_local_order(self, k: int) -> int:
        return 2 * k + 2

    def _fevals_per_base_solve(self, n_substeps: int) -> int:
        return n_substeps + self.use_smoothing

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None = None,
    ) -> tuple[NDArray[np.floating], bool]:
        """modified midpoint method with the posibility of Gragg's smoothing"""
        delta_t = (t_max - t0) / n_steps

        ddelta_x_prev = np.zeros_like(x0)
        ddelta_x_n = delta_t * self.ode_fun(t0, x0)  # start with an Euler step
        t_n = t0 + delta_t
        for _ in range(1, n_steps):
            swaptemp_ddelta_x_n = ddelta_x_n
            ddelta_x_n = ddelta_x_prev + 2 * delta_t * self.ode_fun(
                t_n, x0 + ddelta_x_n
            )
            ddelta_x_prev = swaptemp_ddelta_x_n
            t_n += delta_t
        if self.use_smoothing:
            swaptemp_ddelta_x_n = ddelta_x_n
            ddelta_x_n = 0.5 * (
                ddelta_x_n
                + ddelta_x_prev
                + delta_t * self.ode_fun(t_n, x0 + ddelta_x_n)
            )

            tol_consistency = self.atol_consistency + self.rtol_consistency * (
                ddelta_x_n + x0
            )
            if self.norm((swaptemp_ddelta_x_n - ddelta_x_n) / tol_consistency) > 1.0:
                return ddelta_x_n, True

        return ddelta_x_n, False


class ModMidpointExtrapolationMass(ExtrapolationSolver):
    """This extrapolation method is based around the modified midpoint method. As it is symmetric, the order increases by a factor of 2 in each extrapolation step.
    For this, the "harmonic", "Romberg" and "Bulirsch" substep sequences are made even by doubling each entry.
    With default config a Bulirsch-Stoer method similar to the ODEX code of Hairer1992 or DIFEX1 of Deuflhard1983. Also similar to the Bulirsch-Stoer method but without rational extrapolation.
    This version allows for the specification of a mass matrix for solving implicit ODEs
    """

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        mass_matrix: NDArray[np.floating],
        table_size: int = 10,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        use_smoothing: bool = False,
        consistency_threshold: float = 0.75,
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic_even",
                "Romberg_even",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "harmonic_even",
        implicit_rel_costs: ImplicitRelCosts | None = None,
        dtype: DTypeLike = np.double,
    ):
        self.use_smoothing = use_smoothing

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=True,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )
        if not (self.substep_seq % 2 == 0).all():
            logger.warning(
                "Order reduction due to uneven step sequence. Provided orders and control might not work."
            )
            assert self.use_smoothing or (self.substep_seq % 2 == 1).all(), (
                "Step sequence is neither odd, nor uses smoothing. Extrapolation will not be succesfull"
            )

        # required for consistency checks
        self.norm = self.tol_calc.norm
        self.atol_consistency = 10.0 * np.finfo(self.dtype).eps
        self.rtol_consistency = consistency_threshold

        self._init_implicit(
            num_odes=mass_matrix.shape[0],
            require_jacobian=False,
            mass_matrix=mass_matrix,
            implicit_rel_costs=implicit_rel_costs,
        )
        total_feval_cost_for_k = np.cumsum(
            (self.substep_seq + self.use_smoothing)
            * (1.0 + self.implicit_rel_costs.rel_backsub_cost),
            dtype=self.dtype,
        )
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

        self.lu_and_piv_mass = lu_factor(mass_matrix)

    def get_local_order(self, k: int) -> int:
        return 2 * k + 2

    def _fevals_per_base_solve(self, n_substeps: int) -> int:
        return n_substeps + self.use_smoothing

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None = None,
    ) -> tuple[NDArray[np.floating], bool]:
        """modified midpoint method with the posibility of Gragg's smoothing"""
        delta_t = (t_max - t0) / n_steps

        ddelta_x_prev = np.zeros_like(x0)
        ddelta_x_n = lu_solve(
            self.lu_and_piv_mass,
            delta_t * self.ode_fun(t0, x0),
            overwrite_b=True,
            check_finite=False,
        )  # start with an Euler step
        t_n = t0 + delta_t
        for _ in range(1, n_steps):
            swaptemp_ddelta_x_n = ddelta_x_n
            ddelta_x_n = ddelta_x_prev + lu_solve(
                self.lu_and_piv_mass,
                2 * delta_t * self.ode_fun(t_n, x0 + ddelta_x_n),
                overwrite_b=True,
                check_finite=False,
            )
            ddelta_x_prev = swaptemp_ddelta_x_n
            t_n += delta_t
        if self.use_smoothing:
            swaptemp_ddelta_x_n = ddelta_x_n
            ddelta_x_n = 0.5 * (
                ddelta_x_n
                + ddelta_x_prev
                + lu_solve(
                    self.lu_and_piv_mass,
                    delta_t * self.ode_fun(t_n, x0 + ddelta_x_n),
                    overwrite_b=True,
                    check_finite=False,
                )
            )

            tol_consistency = self.atol_consistency + self.rtol_consistency * (
                ddelta_x_n + x0
            )
            if self.norm((swaptemp_ddelta_x_n - ddelta_x_n) / tol_consistency) > 1.0:
                return ddelta_x_n, True

        return ddelta_x_n, False


class ModMidpointExtrapolationRational(ModMidpointExtrapolation):
    """Modification with rational extrapolation. Similar to the Gragg-Bulirsch-Stoer method"""

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        table_size: int = 10,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        use_smoothing: bool = True,
        consistency_threshold: float = 0.75,
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic_even",
                "Romberg_even",
                "Bulirsch_even",
                "fours",
                "SODEX",
            ]
        ) = "Bulirsch_even",
        dtype: DTypeLike = np.double,
    ):

        super().__init__(
            ode_fun=ode_fun,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            use_smoothing=use_smoothing,
            consistency_threshold=consistency_threshold,
            substep_seq=substep_seq,
            dtype=dtype,
        )
        if use_smoothing:
            assert (self.substep_seq % 2 == 0).all(), (
                "smoothing requires an even sub step sequence."
            )

        self.coeffs_Stoer = np.array(
            [
                [
                    (
                        (
                            (self.substep_seq[k] / self.substep_seq[k - j])
                            ** self.order_exponent
                        )
                        if j <= k
                        else None  # will be cast to NaN
                    )
                    for j in range(1, table_size)
                ]
                for k in range(1, table_size)
            ],
            dtype,
        )

    def fill_extrapolation_table(
        self,
        T_fine_first_order: NDArray[np.floating],
        T_table_k: NDArray[np.floating],
        k: int,
    ) -> None:
        """Increases the accuracy of the estimate for x0 by one order in the stepsize with the help of Richardson extrapolation.
        For this, the number of steps has to be increased over the previous order. Approximations of all orders lower than the target order are computed with this number of steps.
        The function fills a table of the computed approximations to reuse in the next order-increasing step.

        This variant uses rational instead of polynomial extraplation
        """
        T_extrap = T_fine_first_order
        T_coarselow = np.zeros_like(T_fine_first_order)

        # perform repeated Richardson extrapolation until the target order has been reached,
        # T_table_k starts with lower resolution approximations from a previous extrapolation
        # step and is progressively filled with extrapolated values (and the low order solver result)
        # TODO: Bulirsch uses different variables to reduce repeated difference computation
        for j in range(0, k):
            # extraction from array for readability:
            T_coarselowlow = T_coarselow
            T_coarselow = T_table_k[j]
            T_finelow = T_extrap

            delta_T_h = T_finelow - T_coarselow
            delta_T_hk = T_finelow - T_coarselowlow + 1e-16

            T_extrap = T_finelow + delta_T_h / (
                self.coeffs_Stoer[k - 1, j] * (1.0 - delta_T_h / delta_T_hk) - 1.0
            )
            T_table_k[j] = T_finelow

        T_table_k[k] = T_extrap


class LimplicitEulerExtrapolation(ExtrapolationSolver):
    """Extrapolation with the linearly-implicit Euler method as the underlying scheme and therefore usable for stiff problems.
    With default config similar to the SEULEX code of Hairer1992.
    """

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        table_size: int = 10,
        jac_fun: (
            Callable[[float, NDArray[np.floating]], NDArray[np.floating]] | None
        ) = None,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic",
                "harmonic_even",
                "Romberg",
                "Romberg_even",
                "Bulirsch",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "harmonic2",
        mass_matrix: NDArray[np.floating] | None = None,
        num_odes: int | None = None,
        implicit_rel_costs: ImplicitRelCosts | None = None,
        dtype: DTypeLike = np.double,
    ):

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=False,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )

        if num_odes is None:
            assert mass_matrix is not None, (
                "either mass matrix or the number of ODEs has to be specified"
            )
            num_odes = mass_matrix.shape[0]

        self._init_implicit(
            num_odes=num_odes,  # type: ignore
            require_jacobian=True,
            jac_fun=jac_fun,
            mass_matrix=mass_matrix,
            implicit_rel_costs=implicit_rel_costs,
        )

        feval_cost_per_k = (
            self.substep_seq * (1.0 + self.implicit_rel_costs.rel_backsub_cost)
            + self.implicit_rel_costs.rel_lu_cost
            + (
                self.implicit_rel_costs.rel_backsub_cost
                + self.implicit_rel_costs.norm_cost
            )
            * (self.substep_seq >= 2)  # cost of stability check (lu_backsub + norm)
        )
        total_feval_cost_for_k = (
            np.cumsum(feval_cost_per_k, dtype=self.dtype)
            + self.implicit_rel_costs.rel_jac_cost
        )
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

    def get_local_order(self, k: int) -> int:
        return k + 1

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None,
    ) -> tuple[NDArray[np.floating], bool]:
        r"""calculates the specified number of steps with the linearly-implicit euler scheme (Rosenbrock-like) (I - \Delta t J) x^{n+1} = \Delta t f(x^n) with a constant jacobian evaluated at x0"""
        assert jac0 is not None

        delta_t = (t_max - t0) / n_steps
        lu_and_piv = lu_factor(
            self.mass_matrix - delta_t * jac0, overwrite_a=True, check_finite=False
        )

        rhs = delta_t * self.ode_fun(
            t0 + delta_t, x0
        )  # NOTE: t_n + delta_t modification for non-autonomous ODEs
        ddelta_x = lu_solve(lu_and_piv, rhs, overwrite_b=True, check_finite=False)

        t_n = t0 + delta_t
        delta_x_0 = ddelta_x.copy()  # store for stability check
        for n in range(1, n_steps):
            rhs = delta_t * self.ode_fun(
                t_n + delta_t, x0 + ddelta_x
            )  # NOTE: t_n + delta_t modification for non-autonomous ODEs
            ddelta_x += lu_solve(
                lu_and_piv, rhs, overwrite_b=n != 1, check_finite=False
            )  # NOTE: i can not overwrite b for n==1 because of the convergence check

            t_n += delta_t

            if n == 1:  # stability check
                delta_x_1: NDArray[np.floating] = lu_solve(
                    lu_and_piv,
                    b=rhs - self.mass_matrix @ delta_x_0,
                    overwrite_b=True,
                    check_finite=False,
                )
                theta_Lipschitz = (
                    self.tol_calc.get_scaled_error_norm(delta_x_1, x0)
                    / max(
                        self.tol_calc.get_scaled_error_norm(
                            delta_x_0,
                            x0,
                        ),
                        1.0,  # maximum prevents divergence detection if iteration error is already below tolerance
                    )
                )
                if theta_Lipschitz > 1.0:
                    return ddelta_x, True
        return ddelta_x, False


class LimplicitMidpointExtrapolation(ExtrapolationSolver):
    """Extrapolation method using the linearly-implicit midpoint scheme as its base method.
    Applicable to stiff problems and corresponds to the SODEX scheme of Hairer1992 orMETAn1 of Deuflhard1983.

    The "harmonic", "Romberg" and "Bulirsch" substep sequences are made even by doubling each entry.
    """

    def __init__(
        self,
        ode_fun: Callable[[float, NDArray[np.floating]], NDArray[np.floating]],
        table_size: int = 7,
        jac_fun: (
            Callable[[float, NDArray[np.floating]], NDArray[np.floating]] | None
        ) = None,
        step_controller: StepControllerExtrap = StepControllerExtrapKH_HW(),
        tol_calc: ToleranceCalculator = ToleranceCalculator(1e-8, 1e-5),
        use_smoothing: bool = False,
        consistency_threshold: float = 0.75,
        substep_seq: (
            NDArray[np.integer]
            | Literal[
                "harmonic",
                "harmonic_even",
                "Romberg",
                "Romberg_even",
                "Bulirsch",
                "Bulirsch_even",
                "harmonic2",
                "fours",
                "SODEX",
            ]
        ) = "SODEX",
        mass_matrix: NDArray[np.floating] | None = None,
        num_odes: int | None = None,
        implicit_rel_costs: ImplicitRelCosts | None = None,
        dtype: DTypeLike = np.double,
    ):
        self.use_smoothing = use_smoothing

        super().__init__(
            ode_fun=ode_fun,
            substep_seq=substep_seq,
            is_symmetric=True,
            table_size=table_size,
            step_controller=step_controller,
            tol_calc=tol_calc,
            dtype=dtype,
        )
        # required for consistency checks
        self.norm = self.tol_calc.norm
        self.atol_consistency = 10.0 * np.finfo(self.dtype).eps
        self.rtol_consistency = consistency_threshold

        if num_odes is None:
            assert mass_matrix is not None, (
                "either mass matrix or the number of ODEs has to be specified"
            )
            num_odes = mass_matrix.shape[0]
        if use_smoothing:
            assert (self.substep_seq % 2 == 0).all(), (
                "smoothing requires an even sub step sequence."
            )
        self._init_implicit(
            num_odes=num_odes,  # type: ignore
            require_jacobian=True,
            jac_fun=jac_fun,
            mass_matrix=mass_matrix,
            implicit_rel_costs=implicit_rel_costs,
        )

        feval_cost_per_k = (
            (self.substep_seq + self.use_smoothing)
            * (1.0 + self.implicit_rel_costs.rel_backsub_cost)
            + self.implicit_rel_costs.rel_lu_cost
            + self.implicit_rel_costs.norm_cost
            * (self.substep_seq >= 2)  # cost of stability check (norm)
        )
        total_feval_cost_for_k = (
            np.cumsum(feval_cost_per_k, dtype=self.dtype)
            + self.implicit_rel_costs.rel_jac_cost
        )
        self.step_controller.initialize_scheme(
            is_symmetric=self.is_symmetric,
            table_size=self.table_size,
            substep_seq=self.substep_seq,
            total_feval_cost_for_k=total_feval_cost_for_k,
            local_order_func=self.get_local_order,
            dtype=dtype,
        )

    def get_local_order(self, k: int) -> int:
        return 2 * k + 1  # default choice, SIMP1
        # return 2 * k + 2 # possibly more conservative choice, might benmore accurate for nonlinear + highly stiff problems, early? versions of METAN1

    def base_scheme(
        self,
        x0: NDArray[np.floating],
        t0: float,
        t_max: float,
        n_steps: int,
        jac0: NDArray[np.floating] | None,
    ) -> tuple[NDArray[np.floating], bool]:
        """linearly implicit midpoint scheme with optional Gragg-smoothing"""
        assert jac0 is not None

        delta_t = (t_max - t0) / n_steps
        lu_and_piv = lu_factor(
            self.mass_matrix - delta_t * jac0, overwrite_a=True, check_finite=False
        )

        # start with a linearized-implicit euler step
        rhs = delta_t * self.ode_fun(
            t0, x0
        )  # NOTE: evaluation not at t0 + delta_t, might destroy symmetry?
        ddelta_x_n: NDArray[np.floating] = lu_solve(
            lu_and_piv, rhs, overwrite_b=True, check_finite=False
        )
        delta_x = ddelta_x_n.copy()
        delta_x_0: NDArray[np.floating] = ddelta_x_n.copy()

        t_n = t0 + delta_t
        # continue with linearly implicit midpoint
        for n in range(1, n_steps):
            rhs = 2 * (
                delta_t * self.ode_fun(t_n, x0 + ddelta_x_n)
                - self.mass_matrix @ delta_x
            )
            delta_x += lu_solve(lu_and_piv, rhs, overwrite_b=True, check_finite=False)
            ddelta_x_n += delta_x

            t_n += delta_t

            if n == 1:  # stability check
                theta_Lipschitz = (
                    0.5
                    * self.tol_calc.get_scaled_error_norm(delta_x - delta_x_0, x0)
                    / max(self.tol_calc.get_scaled_error_norm(delta_x_0, x0), 1.0)
                )
                if theta_Lipschitz > 1.0:
                    return ddelta_x_n, True

        if self.use_smoothing:  # Bader's smoothing, requires one additional step before which we save the previous value of x
            rhs = 2 * (
                delta_t * self.ode_fun(t_n, x0 + ddelta_x_n)
                - self.mass_matrix @ delta_x
            )
            solve_final = lu_solve(
                lu_and_piv, rhs, overwrite_b=True, check_finite=False
            )  # NOTE: this is not delta_x_final (delta_x_final = delta_x + solve_final)
            ddelta_x_n += 0.5 * solve_final

            tol_consistency = self.atol_consistency + self.rtol_consistency * (
                ddelta_x_n + x0
            )
            if self.norm(0.5 * solve_final / tol_consistency) > 1.0:
                return ddelta_x_n, True

        return ddelta_x_n, False
