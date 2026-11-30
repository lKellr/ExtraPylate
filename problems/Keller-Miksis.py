import logging

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from solvers.embedded import DP54
from solvers.Extrapolation_Scheme import LimplicitEulerExtrapolation

logging.basicConfig(level=logging.DEBUG)
logger_mpb = logging.getLogger("matplotlib")
logger_mpb.setLevel(logging.INFO)

# Keller-Miskis equation for bubble evolution

c = 330 # speed of sound
# TODO: non-dimensionalize
def x_dot(t: float, x: NDArray[np.floating]):
    return np.array(
        [x[1],
         (1. + x[1]/c)*x[0]/rho_l*(p_B-p_A_delayed-p_inf) + 
        ],
        dtype=x.dtype,
    )
t_max = 
x0 = np.array([1.0, 0.0])

time, result, solve_info = DP54(x_dot, x0, t_max)
# solver_seulex = LimplicitEulerExtrapolation(x_dot, num_odes=x0.size, table_size=16)
# time, result, solve_info = solver_seulex.solve(x0, t_max)

fig, ax = plt.subplots()

ax.set_xlabel(r"$t$ (s)")
ax.set_ylabel(r"$R$ (mm)")

ax.plot(time, result[:, 0])
plt.show()