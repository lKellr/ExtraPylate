import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from modules.step_control import StepControllerExtrapKH_HW
from solvers.Extrapolation_Scheme import (
    EulerExtrapolation,
    EulerExtrapolationMass,
    LimplicitEulerExtrapolation,
    LimplicitMidpointExtrapolation,
    ModMidpointExtrapolationMass,
)
import logging

logging.basicConfig(level=logging.DEBUG)
logger_mpb = logging.getLogger("matplotlib")
logger_mpb.setLevel(logging.INFO)

cmap = plt.get_cmap("viridis")


def u_fem(x, u_nodes):
    basis_x = np.array([0.5 * x * (x - 1), 1.0 - x * x, 0.5 * x * (x + 1)])
    return u_nodes @ basis_x


# linear problem from FEM heat equation problem (1D, single quadratic element, dirichlet left, Neumann right)
mass_matrix = 1 / 15 * np.array([[16, 2], [2, 4]])
stiffness_matrix = -1 / 6 * np.array([[16, -8], [-8, 7]])
source_vec = 1 / 3 * np.array([[4], [1]])


def x_dot(t: float, x: NDArray[np.floating]):
    return (stiffness_matrix @ x[:, None] + source_vec).squeeze()


def jac(t: float, x: NDArray[np.floating]):
    return stiffness_matrix


x0 = np.array([0.0, 0.0])
t0 = 0.0
t_max = 5.0

solver_extrap = EulerExtrapolationMass(
    ode_fun=x_dot,
    mass_matrix=mass_matrix,
    table_size=12,
    step_controller=StepControllerExtrapKH_HW(atol=1e-9, rtol=1e-6),
)


time, result, solve_info = solver_extrap.solve(x0, t_max, t0, h_initial=1e-4)

fig, ax = plt.subplots()
x_vec = np.linspace(-1, 1, 21)
for ix_t in range(len(time)):
    ax.plot(
        x_vec,
        u_fem(x_vec, np.hstack([0.0, result[ix_t, :]])),
        color=cmap(ix_t / len(time)),
    )
    ax.plot(
        np.array([-1.0, 0.0, 1.0]),
        np.hstack([0.0, result[ix_t, :]]),
        marker="o",
        linestyle="None",
        color=cmap(ix_t / len(time)),
    )
plt.show()
