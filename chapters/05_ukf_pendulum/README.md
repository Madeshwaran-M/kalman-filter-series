# Chapter 5 (bonus): Unscented Kalman filter vs EKF

Same pendulum as [chapter 4](../04_ekf_pendulum/README.md), now with an unscented Kalman filter running next to the EKF on identical truth and measurements (run *i* uses seed + *i* for both). There are two scenarios: the nominal one from chapter 4, and a harsh one where linearisation breaks down.

The chapter code is in [`ch05.hpp`](ch05.hpp) and [`main.cpp`](main.cpp); the filter itself is generic and lives in [`include/kf/ukf.hpp`](../../include/kf/ukf.hpp).

## The unscented transform

Instead of linearising $g$, pick $2n+1$ sigma points that have exactly the mean $\bar{\mathbf{x}}$ and covariance $P$ of the input:

$$
\mathcal{X}_0 = \bar{\mathbf{x}},\qquad
\mathcal{X}_{i} = \bar{\mathbf{x}} + \left(\sqrt{(n+\lambda)P}\right)_i,\qquad
\mathcal{X}_{n+i} = \bar{\mathbf{x}} - \left(\sqrt{(n+\lambda)P}\right)_i,\qquad i = 1..n
$$

with $\lambda = \alpha^2(n+\kappa) - n$ and $\sqrt{\cdot}$ a Cholesky factor (column $i$). Push every point through the actual nonlinear function, $\mathcal{Y}_j = g(\mathcal{X}_j)$, and fit a Gaussian to the results:

$$
\bar{\mathbf{y}} = \sum_j W^{(m)}_j \mathcal{Y}_j,\qquad
P_y = \sum_j W^{(c)}_j (\mathcal{Y}_j - \bar{\mathbf{y}})(\mathcal{Y}_j - \bar{\mathbf{y}})^\top
$$

$$
W^{(m)}_0 = \frac{\lambda}{n+\lambda},\quad W^{(c)}_0 = W^{(m)}_0 + 1 - \alpha^2 + \beta,\quad W^{(m)}_j = W^{(c)}_j = \frac{1}{2(n+\lambda)}
$$

Here $\alpha = 1$, $\beta = 2$, $\kappa = 3 - n$, which puts the points at $\pm\sqrt{3}\sigma$ and matches the 4th moment of a Gaussian.

## The UKF (additive noise)

To predict, propagate the sigma points through the RK4 step $f$, then $\hat{\mathbf{x}}^- = \sum W^{(m)}_j f(\mathcal{X}_j)$ and $P^- = \sum W^{(c)}_j(\cdot)(\cdot)^\top + Q$.

To update, draw fresh sigma points from $(\hat{\mathbf{x}}^-, P^-)$ and set $\mathcal{Z}_j = h(\mathcal{X}_j)$. Then

$$
S = \sum_j W^{(c)}_j (\mathcal{Z}_j - \hat{\mathbf{z}})(\cdot)^\top + R,\qquad
P_{xz} = \sum_j W^{(c)}_j (\mathcal{X}_j - \hat{\mathbf{x}}^-)(\mathcal{Z}_j - \hat{\mathbf{z}})^\top
$$

$$
K = P_{xz}S^{-1},\qquad \hat{\mathbf{x}} = \hat{\mathbf{x}}^- + K(\mathbf{z} - \hat{\mathbf{z}}),\qquad P = P^- - KSK^\top
$$

No Jacobians are needed. For a linear model the UKF reduces exactly to the Kalman filter, which [`tests/test_filters.cpp`](../../tests/test_filters.cpp) checks.

## $\mathbb{E}[\sin\theta] \neq \sin\mathbb{E}[\theta]$

For $\theta \sim \mathcal{N}(\mu, \sigma^2)$ the exact mean is $\mathbb{E}[\sin\theta] = \sin\mu\, e^{-\sigma^2/2}$. Linearisation always predicts $\sin\mu$ and misses the shift entirely. The UT follows the true mean closely:

![unscented transform](../../docs/img/ch05_unscented_transform.png)

The UT has its own error, though. With points at $\pm\sqrt{3}\sigma$ it overestimates the spread once σ exceeds about 0.4 rad, because a sigma point lands past the peak of $\sin$. For a filter that is the less harmful way to be wrong: an overestimated variance makes it pessimistic rather than overconfident.

## Results (50 Monte Carlo runs each)

The nominal scenario is the one from chapter 4: prior σ = (0.1 rad, 0.1 rad/s), $z$ at 10 Hz, $\sigma_z$ = 5 cm. The harsh scenario has prior σ = (0.35 rad, 0.5 rad/s), $z$ at only 2 Hz, and $\sigma_z$ = 10 cm.

| scenario | filter | RMSE θ [rad] | RMSE ω [rad/s] | ANEES (band 1.48–2.59) | steps inside band |
|---|---|---:|---:|---:|---:|
| nominal | EKF | 0.0203 | 0.0564 | 2.06 | 95% |
| nominal | UKF | 0.0203 | 0.0563 | 2.05 | 96% |
| harsh | EKF | 0.0883 | 0.2101 | 3.18 (overconfident) | 23% |
| harsh | UKF | 0.0783 | 0.1862 | 1.82 (consistent) | 98% |

![consistency](../../docs/img/ch05_consistency.png)

In the nominal scenario the two filters cannot be told apart. When the uncertainty is small compared with the curvature of $f$ and $h$, linearisation is accurate and the cheaper EKF is the sensible choice.

In the harsh scenario the EKF becomes overconfident: its ANEES sits well above the band for most of the run, so the σ it reports is smaller than its real error. The UKF has 11% lower θ RMSE and stays consistent. Almost all of the difference is made in the first few seconds, while the wide prior is still being pushed through the nonlinearity:

![harsh run](../../docs/img/ch05_harsh_run.png)

[`tests/test_consistency_ch05.cpp`](../../tests/test_consistency_ch05.cpp) checks that the UKF is consistent in the nominal scenario, that in the harsh scenario its time-averaged ANEES and ANIS are inside the band while the EKF's ANEES is above it, and that the UKF has the lower RMSE there. For the harsh UKF the required fraction of per-step values inside the band is lowered to 70%, since the true posterior in that case is visibly non-Gaussian.
