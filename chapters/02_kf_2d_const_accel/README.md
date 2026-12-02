# Chapter 2: Kalman filter, 2D constant acceleration, and the steady-state gain

Tracking a target in the plane from noisy position fixes with a constant-acceleration model, then comparing the time-varying Kalman filter against a fixed-gain filter whose gain comes from the discrete algebraic Riccati equation. Code: [`ch02.hpp`](ch02.hpp), [`main.cpp`](main.cpp).

## Model

Per axis the state is $[p,\ v,\ a]$, and the jerk is white noise with PSD $q$ (the *Wiener-process acceleration* model). With $\mathbf{x} = [p_x, v_x, a_x, p_y, v_y, a_y]^\top$:

$$
F_{\text{axis}} = \begin{bmatrix}1 & \Delta t & \tfrac12\Delta t^2\\ 0 & 1 & \Delta t\\ 0 & 0 & 1\end{bmatrix},\qquad
Q_{\text{axis}} = q\begin{bmatrix}
\Delta t^5/20 & \Delta t^4/8 & \Delta t^3/6\\
\Delta t^4/8 & \Delta t^3/3 & \Delta t^2/2\\
\Delta t^3/6 & \Delta t^2/2 & \Delta t
\end{bmatrix}
$$

$F = \mathrm{blkdiag}(F_{\text{axis}}, F_{\text{axis}})$, $Q = \mathrm{blkdiag}(Q_{\text{axis}}, Q_{\text{axis}})$, and $H$ picks out $p_x, p_y$. Settings: $R = \sigma_z^2 I$ with $\sigma_z = 3$ m, $q = 0.05\ \text{m}^2/\text{s}^5$, $\Delta t = 0.1$ s, 60 s.

## The steady-state gain

For a time-invariant, detectable and stabilisable system, the a-priori covariance converges to the solution of the discrete algebraic Riccati equation (DARE):

$$
P_\infty = F\left(P_\infty - P_\infty H^\top (H P_\infty H^\top + R)^{-1} H P_\infty\right)F^\top + Q,
\qquad K_\infty = P_\infty H^\top (H P_\infty H^\top + R)^{-1}
$$

`solve_dare()` simply iterates the Riccati recursion until it stops changing, which takes 396 iterations here. The closed loop $(I - K_\infty H)F$ has spectral radius 0.970, so it is stable. With the gain fixed, the steady-state filter needs no covariance at all:

$$
\hat{\mathbf{x}}_k = F\hat{\mathbf{x}}_{k-1} + K_\infty\left(\mathbf{z}_k - H F \hat{\mathbf{x}}_{k-1}\right)
$$

Per axis this is the classic α-β-γ filter: $K_\infty = [0.1162,\ 0.0718,\ 0.0222]^\top$ gives $\alpha = 0.116$, $\beta = 0.0718\,\Delta t$ and $\gamma = 0.0222\,\Delta t^2$ (up to the usual factor-of-2 conventions). It costs a handful of multiply-adds per step, which is why it is still common on small microcontrollers.

## Results (50 Monte Carlo runs)

| filter | RMSE pos [m] | RMSE pos, t > 10 s [m] | RMSE vel [m/s] |
|---|---:|---:|---:|
| Kalman filter (time-varying $K_k$) | **1.501** | 1.446 | **1.306** |
| steady-state $K_\infty$ | 2.034 | 1.450 | 2.008 |

ANEES = 6.08, inside the band [5.08, 7.00], with 95% of steps inside. ANIS = 2.01, inside [1.48, 2.59], with 92% of steps inside.

![tracking and gain](../../docs/img/ch02_tracking_gain.png)

The time-varying gain starts large because the prior is vague and the first measurements carry most of the information. It settles onto $K_\infty$ (dotted) after about 8 s, and from then on the two filters are practically the same: their late RMSEs differ by 0.3%. The cost of the fixed gain is all in the start-up transient:

![consistency and RMSE](../../docs/img/ch02_consistency.png)

So if the model is time-invariant and a slower start is acceptable, you can compute $K_\infty$ offline and drop $P$ altogether. [`tests/test_jacobians.cpp`](../../tests/test_jacobians.cpp) checks that the DARE solution satisfies the Riccati equation, and [`tests/test_filters.cpp`](../../tests/test_filters.cpp) checks that the time-varying $P_k$ and $K_k$ converge to it.
