# Chapter 4: EKF with nonlinear dynamics, the pendulum

A damped pendulum is released from about 57°, and the only measurement is the horizontal position of the bob. The filter estimates angle and angular rate. This time the dynamics are a nonlinear ODE that has to be integrated numerically, so the main topic is how to get the exact Jacobian of an RK4 step.

Code: [`ch04.hpp`](ch04.hpp), [`main.cpp`](main.cpp).

## Model

State $\mathbf{x} = [\theta,\ \omega]^\top$, with gravity $g$, length $L = 1$ m and damping $b = 0.05\ \text{s}^{-1}$:

$$
\dot{\mathbf{x}} = f_c(\mathbf{x}) = \begin{bmatrix}\omega\\ -\tfrac{g}{L}\sin\theta - b\,\omega\end{bmatrix} + \begin{bmatrix}0\\1\end{bmatrix}w(t),
\qquad
z_k = L\sin\theta_k + v_k
$$

The discrete model $f$ is one classical RK4 step with $\Delta t = 0.01$ s. Process noise is white angular acceleration with PSD $q$:

$$
Q \approx q\begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{bmatrix}
$$

The simulation propagates the truth with the same RK4 step plus samples of $Q$, so the filter's model is exactly right and any inconsistency comes from linearisation.

## The Jacobian of an RK4 step

The continuous Jacobian is $A(\mathbf{x}) = \partial f_c/\partial\mathbf{x} = \begin{bmatrix}0 & 1\\ -\tfrac{g}{L}\cos\theta & -b\end{bmatrix}$. Differentiating each RK4 stage with the chain rule gives the exact Jacobian of the discrete map:

$$
\begin{aligned}
K_1 &= A(\mathbf{x}) \\
K_2 &= A\!\left(\mathbf{x} + \tfrac{\Delta t}{2}\mathbf{k}_1\right)\left(I + \tfrac{\Delta t}{2}K_1\right)\\
K_3 &= A\!\left(\mathbf{x} + \tfrac{\Delta t}{2}\mathbf{k}_2\right)\left(I + \tfrac{\Delta t}{2}K_2\right)\\
K_4 &= A\!\left(\mathbf{x} + \Delta t\,\mathbf{k}_3\right)\left(I + \Delta t\,K_3\right)\\
F &= I + \tfrac{\Delta t}{6}\left(K_1 + 2K_2 + 2K_3 + K_4\right)
\end{aligned}
$$

This is the same as integrating the variational equation $\dot\Phi = A(\mathbf{x}(t))\,\Phi$, $\Phi(0) = I$, with the same RK4 stages, and it is more accurate than the common shortcut $F \approx I + A\Delta t$. The unit test checks it against central finite differences to $10^{-8}$, including at a large step ($\Delta t = 0.1$ s) and far from equilibrium.

The measurement Jacobian is $H = [L\cos\theta\ \ 0]$, which vanishes at θ = ±90°. Near there a measurement tells the linearised filter almost nothing about $\theta$.

## Results (50 Monte Carlo runs, 20 s, $z$ at 10 Hz, $\sigma_z$ = 5 cm)

| | value |
|---|---:|
| θ RMSE | 0.0210 rad (1.20°) |
| ω RMSE | 0.0588 rad/s |
| ANEES (dof 2), band [1.48, 2.59] | 2.10, 98% of steps inside |
| ANIS (dof 1), band [0.65, 1.43] | 0.99, 96% of steps inside |

![pendulum](../../docs/img/ch04_pendulum.png)

![consistency](../../docs/img/ch04_consistency.png)

The prior here is tight (σ = 0.1 rad) and measurements are frequent, so the estimate never strays far from the linearisation point and the EKF is consistent. [Chapter 5](../05_ukf_pendulum/README.md) makes the problem harder and brings in the UKF for comparison.
