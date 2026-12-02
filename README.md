# mpc.pytorch • [![PyPi][pypi-image]][pypi] [![License][license-image]][license]

[pypi-image]: https://img.shields.io/pypi/v/mpc.svg
[pypi]: https://pypi.python.org/pypi/mpc

[license-image]: http://img.shields.io/badge/license-MIT-blue.svg?style=flat
[license]: LICENSE.mit

*A fast and differentiable model predictive control solver for PyTorch.
Crafted by <a href="https://bamos.github.io">Brandon Amos</a>,
Ivan Jimenez,
Jacob Sacks,
<a href='https://www.cc.gatech.edu/~bboots3/'>Byron Boots</a>,
and
<a href="https://zicokolter.com">J. Zico Kolter</a>.*

---

+ [More details are available on the project website](http://locuslab.github.io/mpc.pytorch)
+ This branch brings the solver up to date with current PyTorch (2.x),
  NumPy 2 and Python 3.9 - 3.14, fixes a memory leak, wrong `AUTO_DIFF`
  parameter gradients and a batch-coupling bug in the box-QP solver, and
  makes it several times faster.
  See [CHANGELOG.md](CHANGELOG.md).

## Install

```
pip install -e .            # the solver: needs only torch and numpy
pip install -e ".[test]"    # + pytest, cvxpy, numdifftools
pip install -e ".[examples]"
```

## Usage

```python
import torch
from mpc import mpc
from mpc.mpc import QuadCost, LinDx

device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_batch, n_state, n_ctrl, T = 1024, 3, 2, 10
n_sc = n_state + n_ctrl

# A random PSD quadratic cost and linear dynamics.
C = torch.randn(T, n_batch, n_sc, n_sc, device=device)
C = (C.transpose(-1, -2) @ C).requires_grad_()
c = torch.randn(T, n_batch, n_sc, device=device)
F = torch.cat((
    torch.eye(n_state, device=device).repeat(T-1, n_batch, 1, 1),
    torch.randn(T-1, n_batch, n_state, n_ctrl, device=device)), dim=3)
x_init = torch.randn(n_batch, n_state, device=device)

x, u, costs = mpc.MPC(
    n_state, n_ctrl, T,
    u_lower=-1., u_upper=1.,      # box constraints on the controls
    lqr_iter=20, verbose=-1, exit_unconverged=False,
)(x_init, QuadCost(C, c), LinDx(F))

u[0].sum().backward()             # differentiate through the controller
print(C.grad.shape)
```

Nonlinear dynamics are any `torch.nn.Module` mapping `(x, u)` to the next
state; see `mpc/env_dx` and `examples/`. Their linearisation is selected
with `grad_method`:

| `GradMethods` | needs | notes |
| --- | --- | --- |
| `ANALYTIC` | `dynamics.grad_input(x, u)` | fastest when the Jacobian is cheap to write down |
| `AUTO_DIFF` | nothing | autograd Jacobians, all time steps in one call |
| `FINITE_DIFF` | nothing | central differences, all time steps in one call; step size `fd_eps` |

If the dynamics saturate their own controls, use `mpc.util.saturate(u,
lower, upper)` rather than `torch.clamp`: in recent versions of PyTorch the
derivative of `clamp` is zero on the bound, which is exactly where the
solver puts a saturated control, and the control would then seem to have
no effect on the state.

Every example of a batch stops on its own, as soon as its control step is
shorter than `eps`, and its solution does not depend on what else is in
the batch.

### Running on the GPU

Put `x_init`, the cost and the dynamics on the device; bounds given as
numbers or CPU tensors are moved automatically. The solver is sequential
in time and works on many tiny matrices, so one solve costs a roughly
fixed number of kernel launches: **the GPU pays off for large batches and
the CPU is faster for small ones.** Measured on a kinematic-bicycle
tracking problem (T=8, 4 states, 2 bounded controls, `eps=1e-3`, up to 10
iLQR iterations, float32, solve + backward, 8-thread AMD laptop CPU vs.
RTX 4060 Laptop, PyTorch 2.15, best of 5):

| batch | 0.0.6 CPU | this branch CPU | this branch GPU |
| ---: | ---: | ---: | ---: |
| 128 | 0.33 s | 0.06 s | 0.20 s |
| 1 024 | 1.5 s | 0.13 s | 0.26 s |
| 8 192 | - | 0.49 s | 0.31 s |
| 32 768 | - | 1.25 s | 0.37 s |

(`ANALYTIC`; on the CPU `AUTO_DIFF` is within 5% of it and `FINITE_DIFF`
20 - 40% slower. In 0.0.6 the same problem takes 2 - 4 s on this GPU at
batch 128 - 1 024, and `FINITE_DIFF` takes 13 s on the CPU at batch 128.)

If the dynamics module mixes information between the rows of a batch (for
example batch normalisation in training mode), pass `vectorize=False`.

## Tests

```
pytest -q
```

`tests/test_mpc.py` checks the solver against cvxpy and numdifftools,
`tests/test_regressions.py` covers gradients with respect to the
parameters of the dynamics, memory growth, and CPU/GPU parity.
