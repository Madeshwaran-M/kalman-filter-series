# Chapter 3: EKF, range-bearing localisation with known landmarks

A wheeled robot drives in circles. It knows the speed and turn rate it commanded, and it measures range and bearing to any landmark (at a known position) within 9 m. Both the motion and the measurement model are nonlinear, which is where the extended Kalman filter comes in. Code: [`ch03.hpp`](ch03.hpp), [`main.cpp`](main.cpp).

## Models

State $\mathbf{x} = [p_x,\ p_y,\ \theta]^\top$, control $\mathbf{u} = [v,\ \omega]^\top$. Unicycle motion (Euler step):

$$
\mathbf{x}_{k+1} = f(\mathbf{x}_k, \mathbf{u}_k) =
\begin{bmatrix} p_x + v\Delta t\cos\theta\\ p_y + v\Delta t\sin\theta\\ \theta + \omega\Delta t\end{bmatrix}
$$

The robot executes $\mathbf{u} + \mathbf{n}_u$ with $\mathbf{n}_u \sim \mathcal{N}(0, M)$, $M = \mathrm{diag}(\sigma_v^2, \sigma_\omega^2)$. The filter only knows the command.

Range-bearing measurement to landmark $\mathbf{m} = [m_x, m_y]$, with $\delta_x = m_x - p_x$, $\delta_y = m_y - p_y$ and $q = \delta_x^2 + \delta_y^2$:

$$
\mathbf{z} = h(\mathbf{x}) = \begin{bmatrix}\sqrt{q}\\ \operatorname{atan2}(\delta_y, \delta_x) - \theta\end{bmatrix} + \mathbf{v},\qquad
\mathbf{v}\sim\mathcal{N}\!\left(0, \mathrm{diag}(\sigma_r^2, \sigma_b^2)\right)
$$

## The EKF

Linearise about the current estimate:

$$
F = \frac{\partial f}{\partial \mathbf{x}} = \begin{bmatrix}1 & 0 & -v\Delta t\sin\theta\\ 0 & 1 & v\Delta t\cos\theta\\ 0 & 0 & 1\end{bmatrix},\quad
G = \frac{\partial f}{\partial \mathbf{u}} = \begin{bmatrix}\Delta t\cos\theta & 0\\ \Delta t\sin\theta & 0\\ 0 & \Delta t\end{bmatrix},\quad
H = \frac{\partial h}{\partial \mathbf{x}} = \begin{bmatrix}-\delta_x/\sqrt{q} & -\delta_y/\sqrt{q} & 0\\ \delta_y/q & -\delta_x/q & -1\end{bmatrix}
$$

$$
\hat{\mathbf{x}}^- = f(\hat{\mathbf{x}}, \mathbf{u}),\qquad P^- = F P F^\top + G M G^\top
$$

The control noise is mapped into state space through $G$, so $Q = GMG^\top$ has rank 2 and changes with heading. Each visible landmark is then processed as its own update, one after another. That is allowed because the measurement noises of different landmarks are independent:

$$
\mathbf{y} = \mathbf{z} - h(\hat{\mathbf{x}}^-),\quad y_2 \leftarrow \operatorname{wrap}(y_2),\quad
S = HP^-H^\top + R,\quad K = P^-H^\top S^{-1}
$$

Practical details:

1. The bearing innovation has to be wrapped to $(-\pi, \pi]$. Otherwise a landmark near ±180° produces a 2π innovation and the estimate jumps.
2. The estimated heading is wrapped after each update, and the heading error is wrapped when computing NEES.
3. A wrong Jacobian does not crash anything; the filter just slowly becomes overconfident. [`tests/test_jacobians.cpp`](../../tests/test_jacobians.cpp) compares $F$, $G$ and $H$ with finite differences at 50 to 100 random points each.

## Results (50 Monte Carlo runs, 120 s, measurements at 2 Hz)

| | value |
|---|---:|
| position RMSE (EKF) | 0.130 m |
| position RMSE (dead reckoning, same commands) | 2.351 m |
| heading RMSE | 1.43° |
| ANEES (dof 3), band [2.36, 3.72] | 2.96, 92% of steps inside |
| ANIS (dof 2, per landmark), band [1.59, 2.46] | 2.00, 94% of steps inside |

![localisation](../../docs/img/ch03_localisation.png)

For the first 10 s only one landmark is in range. A single range-bearing fix pins down position, but heading only becomes well observable once the robot has moved relative to the landmark. That is why the heading 3σ band shrinks slowly at first and then drops sharply when a second landmark comes into range at t ≈ 10 s. After that it grows and shrinks as landmarks enter and leave sensor range.

![consistency](../../docs/img/ch03_consistency.png)

With modest noise and frequent fixes the linearisation error is small and the EKF is consistent. Chapter 5 has a case where it is not.
