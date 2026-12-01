# TODO
- rewrite in C++

## Extrapolation
- rational extrapolation is not working good enough? Why is ODEX rational so good in convergence case (too good?) but so bad in extrapolation case? Note: it is good because of the different step sequence!
- Deuflhard control not working at k=1
- Deuflhard control correctly with information theory, storing which errors fail how often
- PI control
- Shampine SIMP control
- monitor growth of basic_scheme solutions? Early versions of METAN1

- find good default values for implicit_rel_costs (will depend on the equation, maybe even provide a function to find it automatically?)

- recompute Jacobian only if theta is above some tolerance
- step shortening (at end) handled by controller

# Notes
- AB convergence rate is not better than starter order (Euler or Midpoint)
- ODEX use order 2*(k+1) with even step sequences, this would make very high orders easily tangible, if the scheme did not suffesr as much from cancellation; the lowest order is 4!. only for and 8 are really usable
- DP54 has a worse relationship between work and timings than extrapolation schemes, I expected the inverse due to overhead in extrapolation solvers. Somehow the timing of ODEX is not very strongly dependent on the precision requirements (at least for the tested problem and precisions)
- in my test problem, RKX does really well (better than DP54). But this is probably specific to the problem. I even have to increase the initial step size, else the errors are tool small to be measureable for the solver. THe performance is worse iin the DUffing problem.
- ModMidpointExtrapolationMass has bad stability properties compared to the other solvers that take a mass matrix (see heatFEM problem)
- the numerical cancellation problems are real. Orders greater than 8 are already questionable, unless step sizes can be kept very long.
- LImpicit Euler takes long to get into asymptotic region (comparatively large errors for larger step sizes)
- only linear order for ModMidpointExtrapolation when using an uneven step sequence. Order should not deteriorate thast fast
- rational extrapolation seems to be stuck at order 6 maximum (Bulirsch_even and harmonic:even). With Romberg_even, the performance is a bit better. This is not an issue of cancellation errors
- using smoothing for SODEX changes the (controversial) order from 2*(k+1) to 2*k+1 (the lower of the possible ones!)
