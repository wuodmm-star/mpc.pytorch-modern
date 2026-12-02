# Changelog

## 0.1.0

A maintenance release that makes the solver work on current PyTorch
(2.x), NumPy 2 and Python 3.9 - 3.14, fixes several long-standing defects
and makes it considerably faster on both the CPU and the GPU. The public
API (`MPC`, `QuadCost`, `LinDx`, `GradMethods`, `LQRStep`, `pnqp`, the
dynamics and the environments) is unchanged; code written against 0.0.6
keeps working.

### Fixed

- **Memory leak.** Every LQR step used to define a new autograd `Function`
  class and keep its solution alive through it, which leaked a few hundred
  KB per differentiable solve. There is now a single module-level
  `LQRStepFn`; repeated solves no longer accumulate tensors or classes.
- **Wrong gradients with respect to the parameters of the dynamics with
  `GradMethods.AUTO_DIFF`.** The Jacobian of the dynamics was computed
  without `create_graph`, so the derivative lost the dependence of the
  Jacobian on the parameters. `AUTO_DIFF` now agrees with `ANALYTIC` and
  with finite differences of the whole solve.
- `AUTO_DIFF` crashed when the solver was called under `torch.no_grad()`.
- **The box-QP solver (`pnqp`) coupled the examples of a batch.** Its line
  search stopped as soon as one example was satisfied and the others took
  steps that increased their objective, so on ill-conditioned problems a
  share of the batch came back far from the optimum (and the result of an
  example depended on what else was in the batch). Every example now has
  its own line search, with a fallback to a Newton step on a reduced free
  set when the clamped step is not a descent direction. On random QPs
  with condition numbers up to 1e6 the batched solve now matches an exact
  reference for every example.
- **Accuracy floor with control bounds.** `pnqp` returned without taking
  its last Newton step once that step was shorter than 1e-4, which capped
  the accuracy of bounded solves at about 1e-4 whatever `eps` was. The
  step is now taken, and when it would leave the box (a coordinate that
  has to end up on its bound) the iterations go on instead of stopping
  there. Bounded solves agree with an independent optimizer to 1e-8 and
  no longer depend on the rest of the batch.
- **Controls within round-off of a bound.** `pnqp` only treated a
  coordinate as clamped when it was exactly equal to its bound. One that
  was 1e-16 away from the bound it was pushed against counted as free: no
  multiple of the clamped Newton step is acceptable then, and the example
  was left with a free set that was wrong. The feedback gains computed
  from that set made bounded solves jump away from a point they had
  converged to, or never converge. Coordinates within round-off of a
  bound now count as being on it, in the backward pass as well (whose
  absolute tolerance of 1e-8 was below the resolution of single
  precision). On random bounded problems every example the solver reports
  as converged satisfies the optimality conditions of the true problem to
  1e-7.
- **The line search could not resolve small steps.** It compared the total
  costs of two trajectories, whose difference is lost in round-off once
  the step is small: in single precision good steps were rejected at
  random below about 1e-3, and the solve got no further whatever `eps` and
  `lqr_iter` were. For a quadratic cost the change is now computed from
  the difference between the trajectories, and a change below the
  round-off of the states does not count as an increase. For the same
  reason the best iterate is recorded with an allowance for the round-off
  of its cost on top of `best_cost_eps`, whose default of 1e-4 is below
  the resolution of single-precision costs in the hundreds.
  Single-precision solves now converge to about 1e-5.
- **The norm of the control step was not taken per example.** The step
  `[T, n_batch, n_ctrl]` was regrouped as `[n_batch, T*n_ctrl]` without
  moving the batch dimension first, so every "per-example" norm mixed
  several examples and time steps. With `detach_unconverged` (the default)
  one unconverged example therefore detached, and zeroed the gradient of,
  other examples or the whole batch, while unconverged examples could be
  differentiated through.
- **The bundled pendulum and cartpole environments on current PyTorch.**
  They saturate their controls with `clamp`, whose derivative on the bound
  went from one to zero in newer versions of PyTorch. The solver puts
  controls exactly on their bounds, where `AUTO_DIFF` then reported that
  they had no effect on the state: saturated examples never converged
  (and were detached), alternating between two sets of controls until
  `lqr_iter` ran out. The environments now use `util.saturate`, a clamp
  whose derivative is one on the bounds in every version.
- A rollout with a non-finite cost (diverging dynamics, NaNs) was accepted
  by the line search and poisoned the solve. Such steps are rejected and
  the example keeps its trajectory.
- `slew_rate_penalty` crashed with `LinDx` dynamics, and `prev_ctrl` had to
  be shaped `[1, n_batch, n_ctrl]`.
- `T=1` works with every `grad_method`.
- `FINITE_DIFF` used a step of 1e-4 in single precision, where round-off
  made the Jacobians accurate to only about 1e-3. The step is now 3e-3
  for float32 (20-40x more accurate on the bundled dynamics) and can be
  set with `fd_eps`.
- A `TypeError` in the backward pass when the outputs of the solver were
  reached by back-propagation in some configurations (#47).
- `backprop=False` was ignored. It now skips building the differentiable
  solution and returns detached tensors.
- Integer control bounds (`u_lower=-1`) crashed.
- The solver, the environments, the examples and the tests no longer use
  APIs that were removed from PyTorch, NumPy, cvxpy and Gym (`Variable`,
  `Tensor.lu`, byte masks, `np.alltrue`, `numpy.testing.dec`, nose,
  `gym`, ...).
- Bounds, masks and the parameters of the bundled environments follow the
  device and dtype of the problem, so a problem can be solved on the GPU
  without moving them by hand.

### Faster

- The candidates of the backtracking line search are evaluated together as
  extra batch rows instead of one after the other.
- `AUTO_DIFF` and `FINITE_DIFF` compute the Jacobians of all time steps in
  one batched call. `FINITE_DIFF` used to loop over every batch element.
- The iLQR iterations run without building autograd graphs; only the final
  fixed point is differentiated.
- Fewer host-device synchronisations and no per-iteration Python loops
  over the batch; small batched matrix products use a formulation that is
  much faster than batched BLAS on the GPU.
- A non-quadratic cost module is expanded for all time steps in one call.
- Every example stops on its own (see "Changed"), and with `vectorize` the
  iterations that remain are only run for the examples that still need
  them.
- An example that can no longer get anywhere new stops instead of using up
  `lqr_iter`: one whose step leaves its controls exactly as they were, or
  brings them back to what they were one step earlier. This returns what
  running all the iterations would.
- `pnqp` tests its steps with the exact change of the quadratic objective
  along the step instead of the difference of two objective values: fewer
  operations, and no cancellation in single precision.
- New `MPC(..., vectorize=True)` flag. Set it to `False` to get the old
  one-call-per-step behaviour, which is needed for a dynamics module whose
  rows are not independent of each other (e.g. batch normalisation in
  training mode).

### Added

- `delta_u` works without control bounds (a pure trust region).
- `util.saturate(x, lower, upper)`: a clamp for dynamics models, with a
  derivative of one on the bounds.
- `LinDx(F, f)` broadcasts like `QuadCost`: `F` may be `[n_state, n_tau]`
  or `[T-1, n_state, n_tau]`.
- A `QuadCost`/`LinDx` whose dtype or device differs from `x_init` raises
  a `ValueError` that names the tensor.

### Changed

- **Every example of a batch stops on its own.** It used to be iterated
  until the whole batch had converged (or stopped improving), so easy
  examples got extra iterations, and the solution of an example depended
  on what else was in the batch. An example now stops when its own step is
  shorter than `eps` or when its own cost has not improved for
  `not_improved_lim` iterations, and its solution is the same whether it is
  solved alone or in a batch. Solutions are as accurate as `eps` asks for,
  which for easy examples is less than the extra iterations used to give:
  lower `eps` if you relied on that. `pnqp` and the unconstrained solve of
  the backward pass treat every example independently as well.
- Because of the two `pnqp` fixes above, bounded problems can differ from
  0.0.6 at the 1e-4 level (the new values are the more accurate ones).
- The solution only carries an autograd graph when the cost, the dynamics
  or `x_init` require grad.

- Failures raise exceptions instead of calling `sys.exit` or `assert
  False`: an unconverged solve with `exit_unconverged=True` raises
  `mpc.mpc.UnconvergedError` (a `RuntimeError` that also derives from
  `AssertionError` for backwards compatibility), invalid arguments raise
  `ValueError`, singular systems raise `RuntimeError`.
- Convergence messages go through `warnings.warn(..., RuntimeWarning)`
  instead of `print`, and stay silent with `verbose=-1`.
- The returned costs are detached.
- Importing `mpc.env_dx` no longer imports matplotlib or selects the `Agg`
  backend; plotting is imported when a frame is drawn. Videos are written
  with the `ffmpeg` found on the `PATH`, or as an animated GIF without it.
- The examples use Gymnasium (`Pendulum-v1`).
- Packaging moved to `pyproject.toml`; the `numpy<2` pin is gone.
- Tests run with pytest; `tests/test_regressions.py` covers the fixes
  above and CPU/GPU parity.
