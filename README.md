# Kalman filters in C++: KF, EKF, UKF, ESKF

Six short chapters on state estimation, each building on the previous one. Every chapter is a small executable that simulates a system, runs a filter on it, checks over 50 Monte Carlo runs whether the filter's covariance matches its actual error, and writes CSVs that a Python script turns into plots.

The filters are header-only C++17 on top of [Eigen](https://eigen.tuxfamily.org), in [`include/kf/`](include/kf). The chapter READMEs derive the equations (GitHub renders the LaTeX). All analytic Jacobians are checked against finite differences in the tests, and every filter is checked with NEES/NIS χ² tests, because a small error alone does not tell you whether the reported covariance can be trusted. Seeds are fixed and the RNG is portable, so the numbers below should reproduce exactly on any compiler.

![ESKF figure-8](docs/img/ch06_trajectory.png)

## Chapters

| # | chapter | filter | problem | main topics |
|---|---|---|---|---|
| 1 | [Linear KF, 1D](chapters/01_linear_kf_1d/README.md) | KF | constant-velocity tracking from noisy position | predict/update, Joseph form, NEES/NIS, Q/R tuning |
| 2 | [KF, 2D constant acceleration](chapters/02_kf_2d_const_accel/README.md) | KF | planar target tracking | process-noise discretisation, steady-state gain from the DARE |
| 3 | [EKF range-bearing](chapters/03_ekf_range_bearing/README.md) | EKF | robot localisation with known landmarks | Jacobians, angle wrapping, sequential updates, observability |
| 4 | [EKF pendulum](chapters/04_ekf_pendulum/README.md) | EKF | nonlinear dynamics, $z = L\sin\theta$ | exact Jacobian of an RK4 step (variational equations) |
| 5 | [UKF pendulum](chapters/05_ukf_pendulum/README.md) | UKF | same as 4, nominal and harsh | unscented transform, where the EKF becomes overconfident |
| 6 | [ESKF IMU + GPS](chapters/06_eskf_imu_gps/README.md) | ESKF | 3D INS: IMU with biases + GPS, figure-8 | quaternion error state, injection and reset, bias observability, GPS outage |

## Results (50 Monte Carlo runs per chapter)

A filter is consistent when the average NEES (ANEES) over the runs lies inside the two-sided 95% χ² band. The "inside" column is the fraction of time steps where it does; about 95% is expected.

| chapter | accuracy (RMSE) | ANEES [95% band] | inside | ANIS [95% band] |
|---|---|---|---:|---|
| 1 Linear KF (Q matched) | pos 0.433 m, vel 0.683 m/s (sensor σ 1 m) | 1.94 [1.48, 2.59] | 93% | 1.01 [0.65, 1.43] |
| 2 KF 2D CA | pos 1.50 m, vel 1.31 m/s (sensor σ 3 m) | 6.08 [5.08, 7.00] | 95% | 2.01 [1.48, 2.59] |
| 3 EKF range-bearing | pos 0.130 m (dead reckoning 2.35 m), heading 1.43° | 2.96 [2.36, 3.72] | 92% | 2.00 [1.59, 2.46] |
| 4 EKF pendulum | θ 0.0210 rad (1.20°), ω 0.0588 rad/s | 2.10 [1.48, 2.59] | 98% | 0.99 [0.65, 1.43] |
| 5 UKF pendulum, nominal | θ 0.0203 rad (EKF 0.0203) | 2.05 [1.48, 2.59] | 96% | n/a |
| 5 UKF pendulum, harsh | θ 0.0783 rad (EKF 0.0883) | 1.82 (EKF 3.18, overconfident) | 98% (EKF 23%) | n/a |
| 6 ESKF IMU + GPS | pos 0.51 m, vel 0.13 m/s, att 2.9°, 1.5 m in a 10 s GPS outage | 15.31 [13.52, 16.56] | 80% | 6.03 [5.08, 7.00] |

Two plots worth looking at first. On the left, the Q sweep from chapter 1, where NEES shows which way the filter is mistuned while RMSE barely changes; on the right, the harsh pendulum case from chapter 5, where the EKF's NEES leaves the band and the UKF's does not.

| Q/R tuning sweep (ch. 1) | UKF vs EKF (ch. 5) |
|---|---|
| ![tuning](docs/img/ch01_tuning_sweep.png) | ![ukf vs ekf](docs/img/ch05_consistency.png) |

### Limitations

- Chapter 6 is consistent on average but not everywhere. Position NEES climbs to about 4.4 during the GPS outage (band upper limit 3.72), so the filter is slightly overconfident while dead-reckoning, and the 15-state ANEES runs a little high during the first lap while yaw is still weakly observable. Only 80% of steps are inside the band.
- Some test thresholds are looser than the textbook 95%. The per-step inside-fraction is required to be at least 85% in general, 70% for the 15-state ESKF NEES and for the harsh-scenario UKF, and 75% for the ESKF position and attitude blocks. The reasons are given in the tests and chapter READMEs: correlated slow bias states in chapter 6 and a visibly non-Gaussian posterior in the harsh pendulum case.
- Everything is simulated, and the simulated sensors follow the same noise models the filters assume. The results show the filters working as designed, not how they cope with unmodelled errors in real sensor data.

## Layout

```
include/kf/            header-only library
  linear_kf.hpp        LinearKF<NX>               predict / update
  ekf.hpp              EKF<NX>                    caller supplies f, F, h-innovation, H
  ukf.hpp              UKF<NX>, unscented_transform   scaled sigma points (van der Merwe)
  update.hpp           Joseph-form Kalman update shared by KF / EKF / ESKF
  quaternion.hpp       skew, Exp/Log, SO(3) right Jacobian, boxplus/boxminus, Euler
  jacobian.hpp         central-difference Jacobian + checker (used by the tests)
  stats.hpp            chi-square cdf/inverse, NEES, MC accumulators, consistency summary
  motion_models.hpp    exact CV / CA discretisation (F, Q)
  rng.hpp              portable reproducible Gaussian RNG
  csv.hpp              tiny CSV writer
chapters/NN_name/      chNN.hpp (model + simulation + Monte Carlo), main.cpp, README.md
tests/                 small test harness (check.hpp) + 10 test executables
tools/plot_all.py      CSV -> PNG (matplotlib) into docs/img/
tools/reproduce.sh     build, test, run, plot
```

## Building

You need a C++17 compiler, CMake 3.16 or newer, Eigen 3.3 or newer, and Python 3 with matplotlib and numpy for the plots.

```bash
sudo apt install build-essential cmake libeigen3-dev python3-matplotlib   # Debian/Ubuntu
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # unit + consistency tests
./build/ch06 results                            # writes results/ch06/*.csv
python3 tools/plot_all.py                       # results/ -> docs/img/*.png
```

`tools/reproduce.sh` does all of the above for every chapter. A full run takes about 6 s, most of it in chapter 6 (50 runs × 24,000 IMU steps of a 15-state filter).

## Tests

The tests use a small harness in [`tests/check.hpp`](tests/check.hpp) rather than an external framework. There are 10 executables, all registered with CTest:

| test | what it checks |
|---|---|
| `test_stats` | χ² quantiles against tables, average-NEES bounds, NEES ~ χ²(n), RNG reproducibility, angle wrapping |
| `test_quaternion` | skew/vee, Exp/Log round trip (incl. tiny and near-π angles), Exp = Rodrigues = AngleAxis, right Jacobian by finite differences, Euler round trip, figure-8 body rate = d/dt of the attitude |
| `test_jacobians` | the checker catches a wrong Jacobian; ch03 $F$, $G$, $H$; ch04 RK4 transition matrix and $H$; ch06 15×15 error-state $F$ and reset $G$; DARE residual |
| `test_filters` | KF = batch weighted least squares; $P_k \to$ DARE; EKF and UKF reduce to the KF on a linear model; UT exact for linear maps; P symmetric PSD for KF / EKF / UKF / ESKF; unit quaternion; Joseph form under ill-conditioning |
| `test_consistency_ch01…06` | Monte Carlo (20 to 50 runs, with different seeds from the executables): time-averaged ANEES and ANIS inside the 95% bounds, most per-step values inside, per-chapter RMSE limits, and some behavioural checks (mistuned Q is flagged, steady-state filter matches the KF after the transient, UKF beats EKF in the harsh case, bounded error in the GPS outage) |

## Conventions

* Hamilton quaternions (Eigen). $\mathbf{q}$ maps body to navigation frame. Attitude errors are local: $\mathbf{q}_t = \hat{\mathbf{q}}\otimes\mathrm{Exp}(\delta\boldsymbol\theta)$.
* Navigation frame ENU, $\mathbf{g} = [0, 0, -9.81]$ m/s².
* Covariance updates use the Joseph form, and $P$ is symmetrised after every step.
* NEES uses `LDLT` solves, not explicit inverses.

## References

* Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001. NEES/NIS tests and the CV/CA models.
* S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005. EKF localisation.
* E. A. Wan, R. van der Merwe, "The unscented Kalman filter for nonlinear estimation", IEEE AS-SPCC, 2000.
* J. Solà, "Quaternion kinematics for the error-state Kalman filter", arXiv:1711.02508, 2017.

## License

[MIT](LICENSE) © 2026 Madeshwaran-M
