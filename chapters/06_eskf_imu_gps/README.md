# Chapter 6: Error-state Kalman filter (ESKF), IMU + GPS

A 3D inertial navigation filter. A 200 Hz IMU (accelerometer and gyroscope, both with slowly wandering biases) is integrated into position, velocity and attitude, and 5 Hz GPS position and velocity fixes correct the drift. Attitude is a unit quaternion, and that is the reason for the error-state formulation.

Code: [`ch06.hpp`](ch06.hpp), [`main.cpp`](main.cpp), and the rotation helpers in [`include/kf/quaternion.hpp`](../../include/kf/quaternion.hpp).

## Why an error-state filter

A quaternion has 4 numbers but only 3 degrees of freedom. A 4×4 covariance on it is singular, and an additive update $\mathbf{q} + \delta\mathbf{q}$ leaves the unit sphere. The ESKF avoids both problems by splitting the state in two:

* a nominal state $\mathbf{x}$, integrated with the full nonlinear kinematics and no noise;
* a small error state $\delta\mathbf{x}$ with a minimal parameterisation (3 numbers for attitude). It stays close to zero, so linearising around it works well. This is what the Kalman filter estimates.

| | nominal $\mathbf{x}$ (16) | error $\delta\mathbf{x}$ (15) | composition |
|---|---|---|---|
| position | $\mathbf{p}$ | $\delta\mathbf{p}$ | $\mathbf{p}_t = \mathbf{p} + \delta\mathbf{p}$ |
| velocity | $\mathbf{v}$ | $\delta\mathbf{v}$ | $\mathbf{v}_t = \mathbf{v} + \delta\mathbf{v}$ |
| attitude | $\mathbf{q}$ (body → nav) | $\delta\boldsymbol{\theta}$ | $\mathbf{q}_t = \mathbf{q}\otimes\mathrm{Exp}(\delta\boldsymbol{\theta})$ |
| accel bias | $\mathbf{b}_a$ | $\delta\mathbf{b}_a$ | $\mathbf{b}_{a,t} = \mathbf{b}_a + \delta\mathbf{b}_a$ |
| gyro bias | $\mathbf{b}_g$ | $\delta\mathbf{b}_g$ | $\mathbf{b}_{g,t} = \mathbf{b}_g + \delta\mathbf{b}_g$ |

The navigation frame is ENU with $\mathbf{g} = [0, 0, -9.81]^\top$. Attitude errors are local, i.e. expressed in the body frame. $\mathrm{Exp}(\boldsymbol\phi)$ maps a rotation vector to the quaternion $[\cos\frac{|\boldsymbol\phi|}{2},\ \sin\frac{|\boldsymbol\phi|}{2}\frac{\boldsymbol\phi}{|\boldsymbol\phi|}]$, and $\mathrm{Log}$ is its inverse.

## Sensors

$$
\mathbf{a}_m = R^\top(\mathbf{a} - \mathbf{g}) + \mathbf{b}_a + \mathbf{n}_a,\qquad
\boldsymbol\omega_m = \boldsymbol\omega + \mathbf{b}_g + \mathbf{n}_g,\qquad
\dot{\mathbf{b}}_a = \mathbf{n}_{ba},\quad \dot{\mathbf{b}}_g = \mathbf{n}_{bg}
$$

| parameter | value |
|---|---|
| accel white noise $\sigma_a$ | 0.02 m/s²/√Hz |
| gyro white noise $\sigma_g$ | 1e-3 rad/s/√Hz (0.057 °/s/√Hz) |
| accel bias random walk $\sigma_{ba}$ | 5e-4 m/s³/√Hz |
| gyro bias random walk $\sigma_{bg}$ | 2e-5 rad/s²/√Hz |
| initial bias σ | 0.1 m/s², 0.01 rad/s (0.57 °/s) |
| GPS position σ (E, N, U) | 0.5, 0.5, 1.0 m |
| GPS velocity σ (E, N, U) | 0.1, 0.1, 0.2 m/s |
| rates | IMU 200 Hz, GPS 5 Hz, GPS outage from 70 to 80 s |

The true trajectory is an analytic figure-8, $\mathbf{p} = [20\sin\omega t,\ 10\sin 2\omega t,\ 10 + 2\sin\omega t]$ with a 40 s period. Heading follows the velocity, and roll and pitch oscillate by up to about 6°. Position, velocity, acceleration, attitude and body rate are all in closed form, so the simulated IMU is exactly consistent with the trajectory. A unit test checks the analytic body rate against the numerical derivative of the attitude.

## Nominal propagation (every IMU sample)

$$
\begin{aligned}
\mathbf{a}_n &= R(\mathbf{q})(\mathbf{a}_m - \mathbf{b}_a) + \mathbf{g}\\
\mathbf{p} &\leftarrow \mathbf{p} + \mathbf{v}\Delta t + \tfrac12\mathbf{a}_n\Delta t^2\\
\mathbf{v} &\leftarrow \mathbf{v} + \mathbf{a}_n\Delta t\\
\mathbf{q} &\leftarrow \mathbf{q}\otimes\mathrm{Exp}\big((\boldsymbol\omega_m - \mathbf{b}_g)\Delta t\big)
\end{aligned}
$$

## Error-state covariance propagation

Let $\mathbf{a}_b = \mathbf{a}_m - \mathbf{b}_a$ and $\boldsymbol\phi = (\boldsymbol\omega_m - \mathbf{b}_g)\Delta t$. Linearising the composition above gives $P \leftarrow F P F^\top + Q$ with

$$
F = \begin{bmatrix}
I & I\Delta t & -\tfrac12 R[\mathbf{a}_b]_\times\Delta t^2 & -\tfrac12 R\Delta t^2 & 0\\
0 & I & -R[\mathbf{a}_b]_\times\Delta t & -R\Delta t & 0\\
0 & 0 & \mathrm{Exp}(\boldsymbol\phi)^\top & 0 & -J_r(\boldsymbol\phi)\Delta t\\
0 & 0 & 0 & I & 0\\
0 & 0 & 0 & 0 & I
\end{bmatrix}
$$

$$
Q = \begin{bmatrix}
\tfrac14\sigma_a^2\Delta t^3 I & \tfrac12\sigma_a^2\Delta t^2 I & & & \\
\tfrac12\sigma_a^2\Delta t^2 I & \sigma_a^2\Delta t\, I & & & \\
& & \sigma_g^2\Delta t\, I & & \\
& & & \sigma_{ba}^2\Delta t\, I & \\
& & & & \sigma_{bg}^2\Delta t\, I
\end{bmatrix}
$$

$[\cdot]_\times$ is the skew-symmetric matrix and $J_r$ is the right Jacobian of SO(3). This $F$ is the exact first-order Jacobian of one discrete propagation step, not the $I + A\Delta t$ approximation. [`tests/test_jacobians.cpp`](../../tests/test_jacobians.cpp) checks it by finite differences: it perturbs the nominal state by $\delta\mathbf{x}$, propagates both copies, and compares the resulting error. They agree to $10^{-6}$ at $\Delta t$ = 5 ms and at 100 ms.

## GPS update, injection and reset

GPS observes position and velocity, which are linear in the error state: $H = [\,I\ \ 0\ \ 0\ \ 0\ \ 0;\ \ 0\ \ I\ \ 0\ \ 0\ \ 0\,]$ and $\mathbf{y} = [\mathbf{z}_p - \mathbf{p};\ \mathbf{z}_v - \mathbf{v}]$. A standard Joseph-form Kalman update gives the error estimate $\delta\hat{\mathbf{x}} = K\mathbf{y}$, which is then injected into the nominal state:

$$
\mathbf{p} \leftarrow \mathbf{p} + \delta\hat{\mathbf{p}},\quad \mathbf{q} \leftarrow \mathbf{q}\otimes\mathrm{Exp}(\delta\hat{\boldsymbol\theta}),\quad \ldots
$$

After injection the error mean is reset to zero. The attitude error is now expressed around the new nominal attitude, so the covariance has to be transformed to match:

$$
P \leftarrow G P G^\top,\qquad G = \mathrm{blkdiag}\!\left(I, I, I - \left[\tfrac12\delta\hat{\boldsymbol\theta}\right]_\times, I, I\right)
$$

Many implementations skip $G$ because it is close to $I$. The tests check that $G$ matches the true Jacobian of the re-parameterisation to $O(|\delta\hat{\boldsymbol\theta}|^2)$.

## Results (50 Monte Carlo runs, 120 s each)

| quantity | value |
|---|---:|
| position RMSE (3D) | 0.507 m (GPS: 1.22 m 3D) |
| velocity RMSE (3D) | 0.126 m/s |
| attitude RMSE (3D) | 2.90° (dominated by yaw before it converges; see below) |
| position RMSE during the 10 s GPS outage | 1.51 m |
| accel / gyro bias RMSE, last 40 s | 0.0081 m/s², 0.022 °/s |
| ANEES, 15-dof, band [13.52, 16.56] | 15.31, 80% of steps inside |
| ANEES position / attitude, band [2.36, 3.72] | 3.22 / 3.15, 85% / 97% inside |
| ANIS, 6-dof, band [5.08, 7.00] | 6.03, 95% inside |

![trajectory](../../docs/img/ch06_trajectory.png)

During the GPS outage the filter dead-reckons on the IMU alone. The error grows to about 1 to 1.5 m, the 3σ envelope opens up to cover it, and the first fix after the outage pulls it back.

![attitude and biases](../../docs/img/ch06_attitude_bias.png)

Roll and pitch converge within a few seconds, since gravity makes them observable from the first GPS fixes. Yaw is only observable through horizontal acceleration, so it converges as the vehicle turns through the figure-8 and its 3σ shrinks over the first lap. Accelerometer bias is entangled with tilt and the two only separate once the heading has changed, which is why $\mathbf{b}_a$ takes about 30 s to settle while $\mathbf{b}_g$ settles faster.

![consistency](../../docs/img/ch06_consistency.png)

Averaged over the run, ANEES and ANIS are inside their bands, but the filter is not consistent everywhere:

* The 15-dof ANEES is slightly high during the first lap, while yaw and the horizontal accelerometer biases are still weakly observable. Linearising about a 5° yaw error is not exact.
* Position NEES rises to about 4.4 during the outage, above the upper bound of 3.72, so the filter is somewhat overconfident while dead-reckoning. The likely cause is the first-order treatment of the attitude/bias coupling, at a time when no measurement corrects it, but this has not been confirmed.

Neither shows up in an RMSE plot, which is the point of computing NEES.

[`tests/test_consistency_ch06.cpp`](../../tests/test_consistency_ch06.cpp) uses 20 Monte Carlo runs and requires the time-averaged NEES (full, position, attitude) and NIS to be inside their 95% bounds, plus RMSE limits on position, velocity, attitude, both biases, and position during the outage. Because the slow bias states make successive per-step averages strongly correlated, the required fraction of steps inside the band is relaxed to 70% for the full NEES and 75% for the position and attitude blocks. [`tests/test_filters.cpp`](../../tests/test_filters.cpp) checks that $P$ stays symmetric PSD and $\mathbf{q}$ stays unit-norm throughout.
