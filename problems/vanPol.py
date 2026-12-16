from typing import Any
from numpy.typing import NDArray


import numpy as np
from matplotlib import pyplot as plt
from modules.tolerance import ToleranceCalculator
from solvers.explicit import *
from solvers.Extrapolation_Scheme import (
    LimplicitEulerExtrapolation,
    StepControllerExtrapKH_HW,
)
import logging

logging.basicConfig(level=logging.DEBUG)
logger_mpb = logging.getLogger("matplotlib")
logger_mpb.setLevel(logging.INFO)

# van der Pol
# mu = 5.
# x_dot = lambda t, x: np.array([x[1], mu*(1 - x[0]**2)*x[1] - x[0]])
# t_max = 1
# x0 = np.array([2., 0])
# jac = lambda t, x: np.array([[0, 1], [-2*mu*x[0]*x[1] - 1., mu*(1-x[0]**2)]])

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


s = LimplicitEulerExtrapolation(
    ode_fun=x_dot,
    num_odes=2,
    jac_fun=jac,
    tol_calc=ToleranceCalculator(atol=1e-3, rtol=1e-2),
    table_size=12,
)
time, result, solve_info = s.solve(x0, t_max, 1e-3)

fig, ax = plt.subplots()
# ax.plot(result[0], result[1])
ax.plot(time, result[:, 0], marker="o")
plt.show()
