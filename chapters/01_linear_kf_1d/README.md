# Chapter 1: Linear Kalman filter, 1D constant velocity

An object moves along a line and we only get noisy measurements of its position. The filter estimates position and velocity. The second half of the chapter mistunes the process noise $Q$ on purpose and shows how NEES and NIS reveal it.

The model, simulation and Monte Carlo loop are in [`ch01.hpp`](ch01.hpp); [`main.cpp`](main.cpp) writes `results/ch01/*.csv`.

## Model

State $\mathbf{x} = [p,\ v]^\top$. Between samples, the acceleration is white noise with power spectral density $q$ (the *continuous white-noise acceleration* model):

$$
\dot{\mathbf{x}} = \begin{bmatrix}0 & 1\\ 0 & 0\end{bmatrix}\mathbf{x} + \begin{bmatrix}0\\ 1\end{bmatrix} w(t), \qquad \mathbb{E}[w(t)w(s)] = q\,\delta(t-s)
$$

Discretising exactly over a sample time $\Delta t$ gives

$$
\mathbf{x}_{k+1} = F\mathbf{x}_k + \mathbf{w}_k,\qquad
F = \begin{bmatrix}1 & \Delta t\\ 0 & 1\end{bmatrix},\qquad
Q = q\begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{bmatrix}
$$

and the measurement is $z_k = H\mathbf{x}_k + v_k$ with $H = [1\ \ 0]$ and $v_k \sim \mathcal{N}(0, R)$.

## The Kalman filter

Predict:

$$
\hat{\mathbf{x}}^-_{k} = F\hat{\mathbf{x}}_{k-1},\qquad P^-_k = F P_{k-1} F^\top + Q
$$

Update:

$$
\begin{aligned}
\mathbf{y}_k &= z_k - H\hat{\mathbf{x}}^-_k && \text{innovation}\\
S_k &= H P^-_k H^\top + R && \text{innovation covariance}\\
K_k &= P^-_k H^\top S_k^{-1} && \text{Kalman gain}\\
\hat{\mathbf{x}}_k &= \hat{\mathbf{x}}^-_k + K_k \mathbf{y}_k\\
P_k &= (I - K_k H) P^-_k (I - K_k H)^\top + K_k R K_k^\top && \text{Joseph form}
\end{aligned}
$$

The Joseph form keeps $P$ symmetric positive semi-definite in the presence of round-off, and stays correct for a suboptimal gain. Every filter in the series uses it ([`include/kf/update.hpp`](../../include/kf/update.hpp)).

## NEES and NIS

A filter is consistent when its covariance matches the spread of its actual error. With $\mathbf{e}_k = \mathbf{x}_k - \hat{\mathbf{x}}_k$:

$$
\text{NEES}_k = \mathbf{e}_k^\top P_k^{-1}\mathbf{e}_k \sim \chi^2(n_x), \qquad
\text{NIS}_k = \mathbf{y}_k^\top S_k^{-1}\mathbf{y}_k \sim \chi^2(n_z)
$$

Averaged over $N$ independent Monte Carlo runs, $N\cdot\overline{\text{NEES}}_k \sim \chi^2(N n_x)$. That gives a 95% acceptance band

$$
\left[\ \frac{\chi^2_{0.025}(N n_x)}{N},\ \frac{\chi^2_{0.975}(N n_x)}{N}\ \right]
$$

For $N = 50$ and $n_x = 2$ the band is $[1.48,\ 2.59]$. NEES needs the truth, so it is a simulation tool. NIS uses only data, so it also works on a real system.

## Results (50 Monte Carlo runs, 30 s, $\Delta t$ = 0.1 s, $\sigma_z$ = 1 m)

| Q scale | RMSE p [m] | RMSE v [m/s] | ANEES (band 1.48–2.59) | ANIS (band 0.65–1.43) |
|---:|---:|---:|---:|---:|
| 0.001 | 2.418 | 1.274 | 724.34 | 7.08 |
| 0.01 | 1.145 | 1.014 | 86.59 | 2.36 |
| 0.1 | 0.567 | 0.794 | 10.13 | 1.26 |
| **1 (true)** | **0.433** | **0.683** | **1.94** | **1.01** |
| 10 | 0.503 | 0.922 | 1.12 | 0.93 |
| 100 | 0.634 | 1.948 | 1.07 | 0.85 |
| 1000 | 0.779 | 4.477 | 1.12 | 0.72 |

![tuning runs](../../docs/img/ch01_tuning_runs.png)

With $Q$ too small the filter trusts its model too much. It lags the real motion and its ±2σ band is far narrower than the actual error, so NEES blows up (86 at ×0.01). With $Q$ matched, the error stays inside the band about 95% of the time and RMSE is the lowest in the sweep: 0.43 m from a 1 m sensor. With $Q$ too large the filter follows the noisy measurements, the estimate gets jittery and the velocity error doubles. NEES then drops below the band, meaning the filter is pessimistic.

![tuning sweep](../../docs/img/ch01_tuning_sweep.png)

The right panel is the reason to compute NEES at all. RMSE has a shallow minimum and does not tell you which way you are mistuned. NEES does: above the band is overconfident, below it is pessimistic.

![consistency](../../docs/img/ch01_consistency.png)

For the matched filter, 93% of the per-step ANEES values and 95% of the ANIS values are inside the 95% band.

[`tests/test_consistency_ch01.cpp`](../../tests/test_consistency_ch01.cpp) checks that the matched filter is consistent and accurate, that the ×0.01 tuning is flagged as inconsistent, and that the true $Q$ gives the lowest position RMSE.
