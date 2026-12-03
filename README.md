# ExtraPylate
This project provides a very extensible implementation of extrapolation schemes for time integration.

Explicit and implicit methods with variants for implicit ODEs, many different step sequences, rational and polynomial extrapolation, different step controllers are all available.
Two very advanced step controllers for selecting pairs of step size and extrapolation order make for quite efficient schemes.
New schemes or variants of existing schemes can readily be created by subclassing and overriding the relevant methods.

Some examples of schemes that are available or can quickly be created are Bulirsch-Stoer, the schemes ODEX, EULEX, SODEX and SEULEX from Hairer and Wanner and METAN and DIFEX schemes from Deuflhard.

It is also possible to specify a dtype, in order to compute in single precision, or -- probably more useful -- with np.longdouble.

For comparison purposes, there are also python implementations of several standard ODE solvers. This includes Runge-Kutta and basic multistep methods.
Some helper functions for root finding and Jacobian computation are also available.
All methods return function, Jacobian and LU computation/evaluation frequencies and other information so that their relative performance can be compared.

Some test problems are supplied. Additionally, there are scripts to evaluate and compare the different methods and control streategies. This includes a script to collect work-precision diagrams.

# Examples
## work-precision graphs
benchmark problem:
$$
\begin{align*}
  \dot{x}\_0 &= 2 t  x\_0 \log(\max(x\_1, 10^{-3}))\\
  \dot{x}\_1 &=-2 t  x\_1 \log(\max(x\_0, 10^{-3}))
\end{align*}
$$
with $x(t=0) = (1, e)$, $t\_\mathrm{max} = 5$

![work-precision](plots/work_precision_log.png)
_work precision graph for benchmark problem_

The superiority of the adaptive schemes becomes very clear. It is also visible that ODEX is quite competitive with the Dormand-Prince method, even more at high precision requirements. DOP853 is however still better.
EULEX on the other hand exhibits a lower efficiency, even worse than the extrapolated RK scheme.

![work-precision](plots/work_precision_Brusselator.png)
_another work precision graph for the Brusselator problem_

## N-body problem simulation
![N-body](plots/N-body.gif)

## Convergence of extrapolation schemes of increasing order
![convergence](plots/convergence.png)

## Convergence of high order schemes and round-off errors 
![convergence](plots/convergence_delta.png)
_Note that the semingly too-igh convergence rate of ODEX5_rational comes from a different step sequence, which refines more quickly than the harmonic one used with the other schemes. When plotted over the subdivided step size $\frac{H}{n_i}$, the convergence rate is as expected_

At high orders, round-offs in the extrapolation become apparent. The convergence rate plateaus and lower errors can not be reached. One remedy is to use a more accurate floating point representation. With numpy, this can be np.longdouble instead of np.double. This type is more accurante, but it can be 96 bit or 128 bit depending on the platform.
Also, numpy is not really made to use higher precision numbers. It is difficult to make sure numpy really uses longdouble in all operations and does not quitely cast the arrays to double.

A more elegant method has been described by Fukushima. Instead of extrapolating integration results, we extrapolate $\delta x_n = x_n - x_0$.
As can be seen, for ODEX, this improves the error by just as much as by using the longdouble format. For ODEX, the improvement is less, because ODEX requires fewer extrapolation steps to reach the same convergence order.

This improvement has been implemented in ExtraPylate.

For more information:
Fukushima, T. (1996). "Reduction of round-off errors in the extrapolation methods and its application to the integration of Orbital Motion." The Astronomical Journal, 112, 1298. https://doi.org/10.1086/118100 

# Performance on the N-body problem
_N-Body case simulated until T=100 yrs, tolerance settings atol=1e-8, rtol=1e-5_
These implementations are not built for performance. Still, ODEX can be competitive with the standard Dormand-Prince solver at low tolerances. However, then one should really use DOP853, which is much faster than both.


|    | time (s) | steps | f evals | 
| ---|---|---|---|
| EULEX | 1.31 |3313 | 75757 |
| ODEX | 0.88 | 2844 | 57060 |
| ODEX (low tolerance) | 1.27 | 2601 | 1079616|
| DP54-I | 0.74 | 6779| 44821|
| DP54-PI | 0.87 | 7337| 44017|
| DP54 (SciPy) | 0.76 | 6651| 49340 |
| DOP853 (SciPy) | 0.42 | 2409| 30686|

|   | time |
|---|---|
|EULEX | 14.9 |
|ODEX | 10.8 |
|ODEX (low tolerance) | 16.7 |
|DP54-I | 7.0 |
|DP54-PI | 8.6 |
|DP54 (SciPy) | 7.8 |
|DOP853 (SciPy) | 4.9 |
_without Numba jit, steps and number of function evalations are the same as above_

without jitting, the function evaluation for the n-body problem is so expensive (it can't be vectorized) that it dominates the solution process. Solution times are therefore directly proportional to the number of function evaluations.

![energy conservation](plots/energy_conservation.png)
_In the same case, ODEX (which is slightly faster than DP54) has much better energy conservation properties_

# Zhabotinsky-Belousov reaction / Oregonator
$$
\begin{align*}
\begin{split}
  \dot{x}\_0 &= s (x\_1 - x\_1 x\_0 - q x\_0) \\
  \dot{x}\_1 &= 1 / s (-x\_1 - x\_1 x\_0 + f x\_2)\\
  \dot{x}\_2 &=w (x\_0 - x\_2)
\end{split}
\end{align*}
$$
with $s = 7.27$, $q=8.375 \cdot 10^{-6}$, $f=1$, and $w=0.161$.

All three solution components can be plotted:

![BZ](plots/BZ.png)

or just the phase space behavior of the first two components

![BZ_phasespace](plots/BZ_phasespace.png)

|    | time (s) | steps | f evals | Jacobian evals | LU decompositions |
| ---|---|---|---|---|---|
|SEULEX |  0.26 | 219 | 4407 | 261 | 1119 |
|SODEX | 0.14 | 78 | 3082 | 98 | 371 |
| SciPy BDF | 0.14 | 722 | 2198 | 87 | 202 |
| SciPy Radau | 0.176 | 449 | 4371 | 180 | 522 |
_Note that the times are not really representative. Even for comparison purposes, the simulations are a bit too short. Also, the systems that are LU-decomposed are different for the different schemes_

Both in the plots and in the results, the high order capability of the extrapolation schemes is apparent: the steps taken are about 5-10 times larger than those of the other schemes. While, the solution the output points is just as accurate as with the other schemes, the plots look bad due to the linear interpolation between points which are wide apart. So unless one is only interested in the solution at $t_\mathrm{max}$, the extrapolation schemes would require dense outpout by way of an interpolation polynomial which is generated during the solution procedure. This is currently not implemented.
