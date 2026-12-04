import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from modules.tolerance import ToleranceCalculator
from solvers.embedded import *
from solvers.explicit import *
from solvers.Extrapolation_Scheme import EulerExtrapolation
import logging

logging.basicConfig(level=logging.DEBUG)
logger_mpb = logging.getLogger("matplotlib")
logger_mpb.setLevel(logging.INFO)
logger_pil = logging.getLogger("PIL")
logger_pil.setLevel(logging.INFO)


cmap: plt.Colormap = plt.get_cmap("tab20")


def x_dot(t: float, x: NDArray[np.floating]) -> NDArray[np.floating]:
    return np.array(
        [
            2 * t * x[0] * np.log(np.maximum(x[1], 1e-3)),
            -2 * t * x[1] * np.log(np.maximum(x[0], 1e-3)),
        ]
    )


t_max = 5.0
x0 = np.array([1.0, np.e])


def x_analytic(t: float) -> NDArray[np.floating]:
    return np.array([np.exp(np.sin(t * t)), np.exp(np.cos(t * t))]).T


results = dict()
results["BS32"] = BS32(
    x_dot,
    x0,
    t_max,
    tol_calc=ToleranceCalculator(
        atol=1e-5,
        rtol=1e-3,
    ),
)
h = t_max / len(
    results["BS32"][0]
)  # use the same number of steps as the adaptive scheme to show its advantages
results["Euler"] = Euler(x_dot, x0, t_max, h)
results["Midpoint"] = Midpoint(x_dot, x0, t_max, h)
results["Heun"] = Heun(x_dot, x0, t_max, h)
results["AB2"] = AB2(x_dot, x0, t_max, h)
results["AB3"] = AB3(x_dot, x0, t_max, h)
results["PEC"] = PEC(x_dot, x0, t_max, h, n_rep=1)
results["PECE"] = PECE(x_dot, x0, t_max, h, n_rep=1)
results["AB_6"] = AB_k(x_dot, x0, t_max, h, k=6)
results["SSPRK3"] = SSPRK3(x_dot, x0, t_max, h)
results["SSPRK34"] = SSPRK34(x_dot, x0, t_max, h)
results["DP54"] = DP54(
    x_dot,
    x0,
    t_max,
    h_limits=(1e-16, np.inf),
    tol_calc=ToleranceCalculator(
        atol=1e-5,
        rtol=1e-3,
    ),
)
results["RKX4"] = RKX4(
    x_dot,
    x0,
    t_max,
    h_limits=(1e-16, np.inf),
    tol_calc=ToleranceCalculator(
        atol=1e-5,
        rtol=1e-3,
    ),
)
results["RK4"] = RK4(x_dot, x0, t_max, t_max / len(results["DP54"][0]))

solver_eulex = EulerExtrapolation(
    x_dot, table_size=8, tol_calc=ToleranceCalculator(atol=1e-5, rtol=1e-3)
)
results["EULEX"] = solver_eulex.solve(x0, t_max)


# results
fig, axes = plt.subplots(2, 1)
axes[0].set_ylim(-5, 5)
axes[1].set_yscale("log")
axes[1].set_ylabel("error")

t_ref = np.linspace(0, t_max, 101)
axes[0].plot(t_ref, x_analytic(t_ref)[:, 0], label="analyic", linestyle="--")

for i, (scheme_name, (time, result, solve_info)) in enumerate(results.items()):
    axes[0].plot(time, result[:, 0], label=scheme_name, color=cmap(i))
    if "restarts" in solve_info.keys():
        axes[0].plot(
            solve_info["restarts"][0],
            solve_info["restarts"][1],
            color=cmap(i),
            marker="o",
            linestyle="None",
        )

    axes[1].plot(
        time,
        np.linalg.norm(result - x_analytic(time), axis=1),
        label=scheme_name,
        color=cmap(i),
    )

plt.legend(frameon=False)
plt.tight_layout()
plt.show()


#  efficiency
fig, ax = plt.subplots()

ax.set_title("Work-Precision")
ax.set_xlabel("function evaluations")
ax.set_ylabel("error")
ax.set_yscale("log")

for i, (scheme_name, (time, result, solve_info)) in enumerate(results.items()):
    ax.plot(
        solve_info["n_feval"],
        np.mean(np.linalg.norm(result - x_analytic(time), axis=1)),
        label=scheme_name,
        marker="o",
        color=cmap(i),
    )
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
