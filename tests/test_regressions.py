#!/usr/bin/env python3
"""Regression tests for the defects fixed when the solver was modernised.

None of these need cvxpy or numdifftools.
"""

import itertools
import subprocess
import sys
import warnings

import numpy as np
import numpy.testing as npt
import pytest
import torch

from mpc import mpc, util
from mpc.dynamics import AffineDynamics, NNDynamics
from mpc.env_dx import cartpole, pendulum
from mpc.mpc import GradMethods, LinDx, QuadCost, UnconvergedError
from mpc.pnqp import pnqp

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')


def psd(rs, *shape):
    M = torch.from_numpy(rs.randn(*shape))
    return M.transpose(-1, -2).matmul(M) + 0.1*torch.eye(
        shape[-1], dtype=torch.float64)


def linear_problem(seed=0, T=6, n_batch=3, n_state=3, n_ctrl=2, device='cpu'):
    rs = np.random.RandomState(seed)
    n_sc = n_state + n_ctrl
    C = psd(rs, T, n_batch, n_sc, n_sc)
    c = torch.from_numpy(rs.randn(T, n_batch, n_sc))
    F = torch.cat((
        torch.eye(n_state, dtype=torch.float64) + 0.2*torch.from_numpy(
            rs.randn(T-1, n_batch, n_state, n_state)),
        torch.from_numpy(rs.randn(T-1, n_batch, n_state, n_ctrl))), 3)
    f = torch.from_numpy(rs.randn(T-1, n_batch, n_state))
    x_init = torch.from_numpy(rs.randn(n_batch, n_state))
    return [v.to(device).requires_grad_() for v in (C, c, F, f, x_init)]


def nn_problem(grad_method, T=4, n_batch=2, n_state=3, n_ctrl=2, **kwargs):
    """Bounded problem with neural network dynamics; returns the gradient of
    a fixed linear function of the solution w.r.t. the first layer."""
    rs = np.random.RandomState(7)
    n_sc = n_state + n_ctrl
    dx = NNDynamics(n_state, n_ctrl, [10, 10], activation='sigmoid').double()
    with torch.no_grad():
        for p in dx.parameters():
            p.copy_(0.1*torch.from_numpy(rs.randn(*p.shape)))
    C = psd(rs, T, n_batch, n_sc, n_sc)
    c = torch.from_numpy(rs.randn(T, n_batch, n_sc))
    x_init = torch.from_numpy(rs.randn(n_batch, n_state))
    w_u = torch.from_numpy(rs.randn(T, n_batch, n_ctrl))
    w_x = torch.from_numpy(rs.randn(T, n_batch, n_state))
    one = torch.ones(T, n_batch, n_ctrl, dtype=torch.float64)

    def loss():
        x, u, _ = mpc.MPC(
            n_state, n_ctrl, T, u_lower=-one, u_upper=one,
            lqr_iter=200, eps=1e-11, best_cost_eps=0., not_improved_lim=50,
            verbose=-1, exit_unconverged=False, detach_unconverged=False,
            grad_method=grad_method, **kwargs,
        )(x_init, QuadCost(C, c), dx)
        return (w_u*u).sum() + (w_x*x).sum()

    return dx, loss


@pytest.mark.parametrize('vectorize', [True, False])
@pytest.mark.parametrize('grad_method', [
    GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF])
def test_dynamics_gradient_matches_analytic(grad_method, vectorize):
    """AUTO_DIFF used to drop the dependence of the dynamics Jacobian on the
    parameters of the dynamics, which gave wrong parameter gradients."""
    dx, loss = nn_problem(GradMethods.ANALYTIC)
    params = list(dx.parameters())
    ref = torch.autograd.grad(loss(), params)

    dx, loss = nn_problem(grad_method, vectorize=vectorize)
    got = torch.autograd.grad(loss(), list(dx.parameters()))

    rtol = 1e-9 if grad_method == GradMethods.AUTO_DIFF else 1e-6
    for g, r in zip(got, ref):
        npt.assert_allclose(g.numpy(), r.numpy(), rtol=rtol, atol=rtol)


def test_dynamics_gradient_matches_finite_differences_of_the_solve():
    dx, loss = nn_problem(GradMethods.AUTO_DIFF)
    W = dx.fcs[0].weight
    got, = torch.autograd.grad(loss(), W)

    fd = torch.zeros_like(W)
    h = 1e-4
    with torch.no_grad():
        flat = W.view(-1)
        for i in range(flat.numel()):
            w0 = flat[i].item()
            flat[i] = w0 + h
            up = loss()
            flat[i] = w0 - h
            down = loss()
            flat[i] = w0
            fd.view(-1)[i] = (up - down)/(2*h)

    assert ((got - fd).norm()/fd.norm()).item() < 1e-2


@pytest.mark.parametrize('env', [pendulum.PendulumDx, cartpole.CartpoleDx])
def test_physical_parameter_gradient(env):
    """d(solution)/d(mass, length, ...) through AUTO_DIFF, against finite
    differences of the whole solve."""
    proto = env()
    n_state, T, n_batch = proto.n_state, 6, 3
    rs = np.random.RandomState(3)
    th = torch.from_numpy(rs.uniform(-.6, .6, n_batch))
    z = torch.from_numpy(rs.uniform(-.3, .3, (n_batch, 3)))
    if n_state == 3:
        x_init = torch.stack((th.cos(), th.sin(), z[:, 0]), 1)
    else:
        x_init = torch.stack(
            (z[:, 0], z[:, 1], th.cos(), th.sin(), z[:, 2]), 1)
    q, p = proto.get_true_obj()
    Q = torch.diag(q.double()).repeat(T, n_batch, 1, 1)
    p = p.double().repeat(T, n_batch, 1)
    w_u = torch.from_numpy(rs.randn(T, n_batch, 1))

    def loss(params, grad_method):
        x, u, _ = mpc.MPC(
            n_state, 1, T, u_lower=proto.lower, u_upper=proto.upper,
            lqr_iter=300, eps=1e-10, best_cost_eps=0., not_improved_lim=300,
            verbose=-1, exit_unconverged=False, detach_unconverged=False,
            grad_method=grad_method,
        )(x_init, QuadCost(Q, p), env(params))
        return (w_u*u).sum()

    params = proto.params.double().clone().requires_grad_()
    got, = torch.autograd.grad(loss(params, GradMethods.AUTO_DIFF), params)

    fd = torch.zeros_like(got)
    h = 1e-4
    with torch.no_grad():
        for i in range(len(fd)):
            up, down = params.clone(), params.clone()
            up[i] += h
            down[i] -= h
            fd[i] = (loss(up, GradMethods.AUTO_DIFF) -
                     loss(down, GradMethods.AUTO_DIFF))/(2*h)

    assert ((got - fd).norm()/fd.norm()).item() < 2e-2


def test_vectorized_solve_matches_sequential():
    """Evaluating the line-search candidates together must pick the same
    step sizes as trying them one after the other."""
    proto = pendulum.PendulumDx()
    T, n_batch = 12, 16
    rs = np.random.RandomState(0)
    th = torch.from_numpy(rs.uniform(-3., 3., n_batch))
    x_init = torch.stack(
        (th.cos(), th.sin(), torch.from_numpy(rs.uniform(-1, 1, n_batch))), 1)
    q, p = proto.get_true_obj()
    Q = torch.diag(q.double()).repeat(T, n_batch, 1, 1).requires_grad_()
    p = p.double().repeat(T, n_batch, 1)

    out = {}
    for vectorize in (True, False):
        for grad_method in (GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF):
            x, u, costs = mpc.MPC(
                3, 1, T, u_lower=proto.lower, u_upper=proto.upper,
                lqr_iter=30, eps=1e-6, verbose=-1, exit_unconverged=False,
                detach_unconverged=False, grad_method=grad_method,
                max_linesearch_iter=6, vectorize=vectorize,
            )(x_init, QuadCost(Q, p), proto)
            g, = torch.autograd.grad(u.sum(), Q)
            out[vectorize, grad_method] = (x, u, costs, g)

    # Some of the examples do not converge; the gradient at such a point
    # amplifies the round-off that differs between the two code paths.
    for grad_method in (GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF):
        x, u, costs, g = zip(out[True, grad_method], out[False, grad_method])
        for a, b in (x, u, costs):
            npt.assert_allclose(a.detach().numpy(), b.detach().numpy(),
                                rtol=1e-8, atol=1e-8)
        npt.assert_allclose(g[0].numpy(), g[1].numpy(), rtol=1e-6, atol=1e-8)


def test_autodiff_works_without_grad():
    dx, loss = nn_problem(GradMethods.AUTO_DIFF)
    with torch.no_grad():
        value = loss()
    assert not value.requires_grad
    npt.assert_allclose(value.item(), loss().item(), rtol=1e-12)


def test_backprop_false_returns_detached_solution():
    C, c, F, f, x_init = linear_problem()
    x, u, costs = mpc.MPC(3, 2, 6, lqr_iter=5, verbose=-1, backprop=False)(
        x_init, QuadCost(C, c), LinDx(F, f))
    assert not x.requires_grad and not u.requires_grad

    x2, u2, _ = mpc.MPC(3, 2, 6, lqr_iter=5, verbose=-1)(
        x_init, QuadCost(C, c), LinDx(F, f))
    assert u2.requires_grad
    npt.assert_allclose(u.numpy(), u2.detach().numpy())


def test_costs_are_detached_and_backward_runs():
    """Back-propagating through a solve whose inputs require grad used to
    raise a TypeError (locuslab/mpc.pytorch#47) once the returned costs took
    part in the loss."""
    C, c, F, f, x_init = linear_problem()
    x, u, costs = mpc.MPC(
        3, 2, 6, u_lower=-0.5, u_upper=0.5, lqr_iter=20, verbose=-1,
        exit_unconverged=False,
    )(x_init, QuadCost(C, c), LinDx(F, f))
    assert not costs.requires_grad
    (u.sum() + x.sum() + costs.sum()).backward()
    for v in (C, c, F, f, x_init):
        assert v.grad is not None and torch.isfinite(v.grad).all()


def test_scalar_bounds_and_batch_size_inference():
    C, c, F, f, x_init = linear_problem()
    ref = mpc.MPC(3, 2, 6, u_lower=-1., u_upper=1., lqr_iter=20, verbose=-1,
                  exit_unconverged=False)(x_init, QuadCost(C, c), LinDx(F, f))
    # Integer bounds used to crash.
    got = mpc.MPC(3, 2, 6, u_lower=-1, u_upper=1, lqr_iter=20, verbose=-1,
                  exit_unconverged=False)(x_init, QuadCost(C, c), LinDx(F, f))
    npt.assert_allclose(got[1].detach().numpy(), ref[1].detach().numpy())

    # The batch size is taken from x_init when the cost does not carry it.
    C0, c0 = C[0, 0].detach(), c[0, 0].detach()
    x, u, costs = mpc.MPC(3, 2, 6, lqr_iter=5, verbose=-1)(
        x_init, QuadCost(C0, c0), LinDx(F, f))
    assert u.shape == (6, 3, 2) and costs.shape == (3,)


def test_unconverged_raises_a_real_exception():
    proto = pendulum.PendulumDx()
    q, p = proto.get_true_obj()
    x_init = torch.tensor([[0.5403, 0.8415, 0.5]])
    solver = mpc.MPC(
        3, 1, 10, u_lower=proto.lower, u_upper=proto.upper, lqr_iter=1,
        eps=1e-12, verbose=-1, grad_method=GradMethods.AUTO_DIFF)
    with pytest.raises(UnconvergedError):
        solver(x_init, QuadCost(torch.diag(q), p), proto)
    assert issubclass(UnconvergedError, AssertionError)


def test_unconverged_warning_respects_verbose():
    proto = pendulum.PendulumDx()
    q, p = proto.get_true_obj()
    x_init = torch.tensor([[0.5403, 0.8415, 0.5]])
    kwargs = dict(u_lower=proto.lower, u_upper=proto.upper, lqr_iter=1,
                  eps=1e-12, exit_unconverged=False,
                  grad_method=GradMethods.AUTO_DIFF)
    with pytest.warns(RuntimeWarning, match='did not converge'):
        mpc.MPC(3, 1, 10, verbose=0, **kwargs)(
            x_init, QuadCost(torch.diag(q), p), proto)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        mpc.MPC(3, 1, 10, verbose=-1, **kwargs)(
            x_init, QuadCost(torch.diag(q), p), proto)


def test_importing_the_environments_does_not_touch_matplotlib():
    code = ("import sys; from mpc.env_dx import pendulum, cartpole; "
            "sys.exit(int('matplotlib' in sys.modules))")
    assert subprocess.run([sys.executable, '-c', code]).returncode == 0


@cuda
@pytest.mark.parametrize('bounded', [False, True])
@pytest.mark.parametrize('n_ctrl', [1, 2])
def test_cuda_matches_cpu_linear(bounded, n_ctrl):
    out = {}
    for device in ('cpu', 'cuda'):
        C, c, F, f, x_init = linear_problem(n_ctrl=n_ctrl, device=device)
        bounds = dict(u_lower=-0.5, u_upper=0.5) if bounded else {}
        x, u, costs = mpc.MPC(
            3, n_ctrl, 6, lqr_iter=30, verbose=-1, exit_unconverged=False,
            **bounds)(x_init, QuadCost(C, c), LinDx(F, f))
        assert u.device.type == device
        grads = torch.autograd.grad(u.sum() + x.sum(), (C, c, F, f, x_init))
        out[device] = [v.detach().cpu().numpy() for v in (x, u, costs, *grads)]
    for a, b in zip(out['cpu'], out['cuda']):
        npt.assert_allclose(a, b, rtol=1e-7, atol=1e-7)


@cuda
@pytest.mark.parametrize('grad_method', [
    GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF])
def test_cuda_matches_cpu_nonlinear(grad_method):
    """Nonlinear dynamics on the GPU, with the bounds and the parameters of
    the dynamics left on the CPU."""
    proto = pendulum.PendulumDx()
    T, n_batch = 10, 8
    rs = np.random.RandomState(1)
    th = torch.from_numpy(rs.uniform(-1., 1., n_batch))
    x_init = torch.stack(
        (th.cos(), th.sin(), torch.from_numpy(rs.uniform(-1, 1, n_batch))), 1)
    q, p = proto.get_true_obj()
    lower = proto.lower*torch.ones(T, n_batch, 1, dtype=torch.float64)

    out = {}
    for device in ('cpu', 'cuda'):
        params = proto.params.double().clone().requires_grad_()
        Q = torch.diag(q.double()).repeat(T, n_batch, 1, 1).to(device)
        x, u, costs = mpc.MPC(
            3, 1, T, u_lower=lower, u_upper=-lower, lqr_iter=100, eps=1e-9,
            verbose=-1, exit_unconverged=False, detach_unconverged=False,
            grad_method=grad_method,
        )(x_init.to(device), QuadCost(Q, p.double().repeat(T, n_batch, 1).to(device)),
          pendulum.PendulumDx(params))
        assert u.device.type == device
        g, = torch.autograd.grad(u.sum(), params)
        out[device] = [v.detach().cpu().numpy() for v in (x, u, costs, g)]
    for a, b in zip(out['cpu'], out['cuda']):
        npt.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


def random_box_qps(n, cond, n_batch=64, seed=0):
    rs = np.random.RandomState(seed)
    Q = np.linalg.qr(rs.randn(n_batch, n, n))[0]
    ev = np.exp(rs.uniform(0, np.log(cond), (n_batch, n)))
    H = np.einsum('bij,bj,bkj->bik', Q, ev, Q)
    q = rs.randn(n_batch, n)*np.sqrt(ev.max(1, keepdims=True))
    lower = -rs.rand(n_batch, n)
    upper = rs.rand(n_batch, n)
    return [torch.from_numpy(v) for v in (H, q, lower, upper)]


def box_qp_by_enumeration(H, q, lower, upper):
    """Exact optimal values of small box QPs: try every assignment of the
    coordinates to {lower, free, upper} and keep the best feasible point."""
    n_batch, n = q.shape
    best = torch.full((n_batch,), float('inf'), dtype=H.dtype)
    for assign in itertools.product((0, 1, 2), repeat=n):
        assign = torch.tensor(assign)
        free = assign == 1
        x = torch.where(assign == 0, lower, upper)
        x = x.masked_fill(free.expand_as(x), 0.)
        if free.any():
            rhs = -(q + util.bmv(H, x))[:, free]
            x[:, free] = torch.linalg.solve(H[:, free][:, :, free], rhs)
        feasible = ((x >= lower - 1e-12) & (x <= upper + 1e-12)).all(1)
        obj = 0.5*util.bquad(x, H) + util.bdot(q, x)
        best = torch.where(feasible & (obj < best), obj, best)
    return best


@pytest.mark.parametrize('n,cond', [(2, 1e3), (3, 1e6), (4, 1e6)])
def test_pnqp_solves_every_example_of_an_ill_conditioned_batch(n, cond):
    """The line search of pnqp used to be shared by the whole batch: it
    stopped as soon as one example was satisfied, and the others took steps
    that increased their objective. On ill-conditioned batches a tenth of
    the examples came back far from their optimum."""
    H, q, lower, upper = random_box_qps(n, cond)
    best = box_qp_by_enumeration(H, q, lower, upper)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        x, _, If, _ = pnqp(H, q, lower, upper)
    assert ((x >= lower) & (x <= upper)).all()
    obj = 0.5*util.bquad(x, H) + util.bdot(q, x)
    npt.assert_allclose(obj.numpy(), best.numpy(), rtol=1e-9, atol=1e-9)

    # ... and the result does not depend on what else is in the batch.
    singles = torch.cat([
        pnqp(H[i:i+1], q[i:i+1], lower[i:i+1], upper[i:i+1])[0]
        for i in range(H.size(0))])
    npt.assert_allclose(x.numpy(), singles.numpy(), rtol=1e-6, atol=1e-6)


def test_solution_does_not_depend_on_the_rest_of_the_batch():
    proto = pendulum.PendulumDx()
    T, n_batch = 15, 6
    rs = np.random.RandomState(5)
    th = torch.from_numpy(rs.uniform(-3, 3, n_batch))
    x_init = torch.stack(
        (th.cos(), th.sin(), torch.from_numpy(rs.uniform(-1, 1, n_batch))), 1)
    q, p = proto.get_true_obj()
    dx = pendulum.PendulumDx(proto.params.double())

    def solve(x0):
        n = x0.size(0)
        return mpc.MPC(
            3, 1, T, u_lower=proto.lower, u_upper=proto.upper, lqr_iter=60,
            eps=1e-8, not_improved_lim=60, verbose=-1,
            exit_unconverged=False, grad_method=GradMethods.AUTO_DIFF,
            max_linesearch_iter=proto.max_linesearch_iter,
        )(x0, QuadCost(torch.diag(q.double()).repeat(T, n, 1, 1),
                       p.double().repeat(T, n, 1)), dx)[1]

    together = solve(x_init)
    alone = torch.cat([solve(x_init[i:i+1]) for i in range(n_batch)], 1)
    npt.assert_allclose(together.numpy(), alone.numpy(), atol=1e-7)


def slew_objective(u, x_init, C, c, F, f, gamma, prev_u):
    T = u.size(0)
    x, total = x_init, 0.
    for t in range(T):
        tau = torch.cat((x, u[t]), 1)
        last = prev_u if t == 0 else u[t-1]
        total = total + 0.5*util.bquad(tau, C[t]) + util.bdot(tau, c[t]) + \
            0.5*gamma*((u[t] - last)**2).sum(1)
        if t < T-1:
            x = util.bmv(F[t], tau) + f[t]
    return total.sum()


@pytest.mark.parametrize('prev_shape', [None, (2,), (1, 2), (3, 2)])
def test_slew_rate_penalty_with_linear_dynamics(prev_shape):
    """A slew rate penalty with LinDx used to crash, as did a ``prev_ctrl``
    that was not already shaped [1, n_batch, n_ctrl]."""
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    T, n_batch, n_ctrl, gamma = 6, 3, 2, 0.7
    prev = None if prev_shape is None else 0.3*torch.ones(prev_shape).double()
    prev_u = torch.zeros(n_batch, n_ctrl).double() if prev is None else \
        prev.expand(n_batch, n_ctrl)

    x, u, costs = mpc.MPC(
        3, n_ctrl, T, slew_rate_penalty=gamma, prev_ctrl=prev, lqr_iter=20,
        verbose=-1, exit_unconverged=False,
    )(x_init, QuadCost(C, c), LinDx(F, f))

    # The problem is an unconstrained QP in u: one Newton step from zero.
    u0 = torch.zeros(T, n_batch, n_ctrl).double().requires_grad_()
    obj = slew_objective(u0, x_init, C, c, F, f, gamma, prev_u)
    g, = torch.autograd.grad(obj, u0, create_graph=True)
    H = torch.stack([
        torch.autograd.grad(gi, u0, retain_graph=True)[0].reshape(-1)
        for gi in g.reshape(-1)])
    u_ref = -torch.linalg.solve(H, g.detach().reshape(-1)).view_as(u0)

    npt.assert_allclose(u.numpy(), u_ref.numpy(), atol=1e-8)
    npt.assert_allclose(
        costs.sum().item(),
        slew_objective(u_ref, x_init, C, c, F, f, gamma, prev_u).item())


def test_delta_u_without_bounds():
    """A trust region on the controls without box constraints used to hit an
    assertion; it behaves like one with bounds that are never reached."""
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    kwargs = dict(delta_u=0.05, lqr_iter=3, verbose=-1,
                  exit_unconverged=False)
    x, u, _ = mpc.MPC(3, 2, 6, **kwargs)(x_init, QuadCost(C, c), LinDx(F, f))
    x2, u2, _ = mpc.MPC(3, 2, 6, u_lower=-1e6, u_upper=1e6, **kwargs)(
        x_init, QuadCost(C, c), LinDx(F, f))
    npt.assert_allclose(u.numpy(), u2.numpy(), atol=1e-10)
    # Three iterations move every control by at most 3*delta_u.
    assert u.abs().max().item() <= 0.15 + 1e-12
    assert u.abs().max().item() > 0.1


def test_time_invariant_dynamics_and_cost_broadcast():
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    T, n_batch = 6, 3
    C0, c0, F0, f0 = C[0, 0], c[0, 0], F[0, 0], f[0, 0]
    ref = mpc.MPC(3, 2, T, lqr_iter=5, verbose=-1)(
        x_init, QuadCost(C0.expand(T, n_batch, -1, -1),
                         c0.expand(T, n_batch, -1)),
        LinDx(F0.expand(T-1, n_batch, -1, -1), f0.expand(T-1, n_batch, -1)))

    F0, f0 = F0.clone().requires_grad_(), f0.clone().requires_grad_()
    x, u, costs = mpc.MPC(3, 2, T, lqr_iter=5, verbose=-1)(
        x_init, QuadCost(C0, c0), LinDx(F0, f0))
    npt.assert_allclose(u.detach().numpy(), ref[1].numpy(), atol=1e-12)
    gF, gf = torch.autograd.grad(u.sum(), (F0, f0))
    assert gF.shape == F0.shape and gf.shape == f0.shape
    assert gF.abs().sum() > 0 and gf.abs().sum() > 0

    # Time-varying without a batch dimension.
    x, u, costs = mpc.MPC(3, 2, T, lqr_iter=5, verbose=-1)(
        x_init, QuadCost(C[:, 0], c[:, 0]), LinDx(F[:, 0], f[:, 0]))
    assert u.shape == (T, n_batch, 2)


def test_mixed_dtypes_are_reported():
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    with pytest.raises(ValueError, match='single dtype and device'):
        mpc.MPC(3, 2, 6, verbose=-1)(
            x_init.float(), QuadCost(C, c), LinDx(F, f))
    with pytest.raises(ValueError, match='dx.F'):
        mpc.MPC(3, 2, 6, verbose=-1)(
            x_init, QuadCost(C, c), LinDx(F.float(), f.float()))


class DivergingDynamics(torch.nn.Module):
    """Returns NaNs as soon as the controls get large."""

    def forward(self, x, u):
        big = u.abs().sum(1, keepdim=True) > 0.5
        nan = torch.full_like(x, float('nan'))
        return x + 0.1*u.sum(1, keepdim=True) + torch.where(
            big, nan, torch.zeros_like(x))


def test_non_finite_rollouts_are_rejected_by_the_line_search():
    """A NaN cost compared as "not worse", so the line search accepted the
    step and the NaNs spread to the whole solve."""
    n_batch, T = 3, 6
    x_init = torch.from_numpy(np.random.RandomState(0).randn(n_batch, 3))
    C = torch.eye(5).double().repeat(T, n_batch, 1, 1)
    c = -torch.ones(T, n_batch, 5).double()
    x, u, costs = mpc.MPC(
        3, 2, T, lqr_iter=30, verbose=-1, exit_unconverged=False,
        grad_method=GradMethods.AUTO_DIFF,
    )(x_init, QuadCost(C, c), DivergingDynamics())
    assert torch.isfinite(x).all() and torch.isfinite(u).all()
    assert torch.isfinite(costs).all()
    start = util.get_cost(T, torch.zeros_like(u), QuadCost(C, c),
                          DivergingDynamics(), x_init=x_init)
    assert (costs <= start).all() and (costs < start).any()


class QuarticCost(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w

    def forward(self, tau):
        return (self.w*(tau**2 + 0.1*tau**4)).sum(1) + 0.3*tau.sum(1)


def test_module_cost_batched_expansion_matches_per_step():
    rs = np.random.RandomState(4)
    T, n_batch, n_state, n_ctrl = 5, 3, 3, 2
    A = torch.eye(n_state).double() + 0.1*torch.from_numpy(
        rs.randn(n_state, n_state))
    B = torch.from_numpy(rs.randn(n_state, n_ctrl))
    x_init = torch.from_numpy(rs.randn(n_batch, n_state))

    out = []
    for vectorize in (True, False):
        w = torch.ones(n_state + n_ctrl).double().requires_grad_()
        x, u, costs = mpc.MPC(
            n_state, n_ctrl, T, u_lower=-1., u_upper=1., lqr_iter=50,
            verbose=-1, exit_unconverged=False, vectorize=vectorize,
        )(x_init, QuarticCost(w), AffineDynamics(A, B))
        g, = torch.autograd.grad(u.sum(), w)
        out.append((x.detach(), u.detach(), costs, g))
        assert g.abs().sum() > 0
    for a, b in zip(*out):
        npt.assert_allclose(a.numpy(), b.numpy(), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('grad_method', [
    GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF, GradMethods.ANALYTIC])
def test_no_graph_is_attached_when_nothing_requires_grad(grad_method):
    """AUTO_DIFF expansions depend on the (internal) points they are taken
    at, which must not make the solution look differentiable."""
    rs = np.random.RandomState(4)
    A = torch.eye(3).double() + 0.1*torch.from_numpy(rs.randn(3, 3))
    B = torch.from_numpy(rs.randn(3, 2))
    x_init = torch.from_numpy(rs.randn(2, 3))
    w = torch.ones(5).double()
    solver = mpc.MPC(3, 2, 4, lqr_iter=20, verbose=-1,
                     exit_unconverged=False, grad_method=grad_method)

    x, u, _ = solver(x_init, QuarticCost(w), AffineDynamics(A, B))
    assert not x.requires_grad and not u.requires_grad

    x, u, _ = solver(x_init, QuarticCost(w.clone().requires_grad_()),
                     AffineDynamics(A, B))
    assert u.requires_grad
    x, u, _ = solver(x_init, QuarticCost(w),
                     AffineDynamics(A.clone().requires_grad_(), B))
    assert u.requires_grad


def test_finite_differences_are_accurate_in_single_precision():
    """A step of 1e-4 is dominated by round-off in float32."""
    proto = cartpole.CartpoleDx()
    rs = np.random.RandomState(0)
    n_batch = 64
    th = rs.uniform(-3, 3, n_batch)
    z = rs.uniform(-1, 1, (n_batch, 3))
    x = torch.from_numpy(np.stack(
        (z[:, 0], z[:, 1], np.cos(th), np.sin(th), z[:, 2]), 1)).float()
    u = torch.from_numpy(rs.uniform(-2, 2, (n_batch, 1))).float()
    x, u = x.repeat(2, 1, 1), u.repeat(2, 1, 1)

    exact, _ = mpc.MPC(5, 1, 2, grad_method=GradMethods.AUTO_DIFF) \
        .linearize_dynamics(x.double(), u.double(),
                            cartpole.CartpoleDx(proto.params.double()), False)

    def error(**kwargs):
        F, _ = mpc.MPC(5, 1, 2, grad_method=GradMethods.FINITE_DIFF, **kwargs) \
            .linearize_dynamics(x, u, proto, False)
        return (F.double() - exact).abs().max().item()

    assert error() < 2e-4
    assert error(fd_eps=1e-4) > 5*error()


@pytest.mark.parametrize('vectorize', [True, False])
@pytest.mark.parametrize('grad_method', [
    GradMethods.AUTO_DIFF, GradMethods.FINITE_DIFF, GradMethods.ANALYTIC])
def test_single_time_step(grad_method, vectorize):
    """With T=1 there are no dynamics: every control minimizes its own
    box-constrained quadratic."""
    rs = np.random.RandomState(0)
    n_batch = 4
    C = psd(rs, 1, n_batch, 5, 5).requires_grad_()
    c = torch.from_numpy(rs.randn(1, n_batch, 5))
    x_init = torch.from_numpy(rs.randn(n_batch, 3))
    A = torch.eye(3).double()
    B = torch.from_numpy(rs.randn(3, 2))
    x, u, costs = mpc.MPC(
        3, 2, 1, u_lower=-0.3, u_upper=0.3, lqr_iter=10, verbose=-1,
        grad_method=grad_method, vectorize=vectorize,
    )(x_init, QuadCost(C, c), AffineDynamics(A, B))

    q = c[0, :, 3:] + util.bmv(C[0, :, 3:, :3], x_init)
    lower = -0.3*torch.ones(n_batch, 2).double()
    u_ref = pnqp(C[0, :, 3:, 3:].detach(), q.detach(), lower, -lower)[0]
    npt.assert_allclose(u[0].detach().numpy(), u_ref.numpy(), atol=1e-9)
    npt.assert_allclose(x[0].detach().numpy(), x_init.numpy())
    g, = torch.autograd.grad(u.sum(), C)
    assert torch.isfinite(g).all()


@pytest.fixture
def lqr_batch_sizes(monkeypatch):
    """The batch size of every LQR step of the iLQR iterations."""
    sizes = []
    solve_lqr_subproblem = mpc.MPC.solve_lqr_subproblem

    def spy(self, x_init, *args, **kwargs):
        if not kwargs.get('no_op_forward'):
            sizes.append(x_init.size(0))
        return solve_lqr_subproblem(self, x_init, *args, **kwargs)

    monkeypatch.setattr(mpc.MPC, 'solve_lqr_subproblem', spy)
    return sizes


def pendulum_problem(n_batch, T, seed=5):
    proto = pendulum.PendulumDx()
    rs = np.random.RandomState(seed)
    th = torch.from_numpy(rs.uniform(-3, 3, n_batch))
    x_init = torch.stack(
        (th.cos(), th.sin(), torch.from_numpy(rs.uniform(-1, 1, n_batch))), 1)
    q, p = proto.get_true_obj()
    cost = QuadCost(torch.diag(q.double()).repeat(T, n_batch, 1, 1),
                    p.double().repeat(T, n_batch, 1))
    kwargs = dict(u_lower=proto.lower, u_upper=proto.upper, verbose=-1,
                  exit_unconverged=False, grad_method=GradMethods.AUTO_DIFF,
                  max_linesearch_iter=proto.max_linesearch_iter)
    return x_init, cost, pendulum.PendulumDx(proto.params.double()), kwargs


def test_unconverged_examples_are_detached_one_by_one():
    """The norm of the control step was taken over a mix of examples and
    time steps instead of over one example, so a single unconverged example
    detached (and zeroed the gradient of) the whole batch."""
    T, n_batch = 12, 5
    th = torch.tensor([0.05, -0.1, 3.0, 0.2, -0.05]).double()
    thd = torch.tensor([0.1, 0.0, 0.5, -0.2, 0.3]).double()
    x_init = torch.stack((th.cos(), th.sin(), thd), 1)
    _, cost, dx, kwargs = pendulum_problem(1, T)

    def grad(x0):
        x0 = x0.clone().requires_grad_()
        n = x0.size(0)
        x, u, _ = mpc.MPC(3, 1, T, lqr_iter=8, eps=1e-4, **kwargs)(
            x0, QuadCost(cost.C.expand(T, n, 4, 4), cost.c.expand(T, n, 4)),
            dx)
        if not u.requires_grad:
            return torch.zeros_like(x0)
        return torch.autograd.grad(u.sum(), x0)[0]

    together = grad(x_init)
    alone = torch.cat([grad(x_init[i:i+1]) for i in range(n_batch)])
    converged = alone.abs().sum(1) > 0
    assert converged.any() and not converged.all()
    assert ((together.abs().sum(1) > 0) == converged).all()
    npt.assert_allclose(together.numpy(), alone.numpy(), atol=1e-7)


def independent_problem(kind, n_batch=8):
    """A problem whose examples need different numbers of iterations, with
    per-example options: ``solve(rows)`` solves the examples in ``rows``."""
    rs = np.random.RandomState(11)
    T, n_state, n_ctrl = 7, 3, 2
    n_sc = n_state + n_ctrl

    def rand(*shape):
        return torch.from_numpy(rs.randn(*shape))

    scale = torch.from_numpy(rs.uniform(0.2, 4., (n_batch, 1)))
    x_init = scale*rand(n_batch, n_state)
    C, c = psd(rs, T, n_batch, n_sc, n_sc), rand(T, n_batch, n_sc)
    A = torch.eye(n_state).double() + 0.1*rand(n_state, n_state)
    B = rand(n_state, n_ctrl)
    width = torch.from_numpy(rs.uniform(0.2, 1.5, (T, n_batch, n_ctrl)))
    dx = NNDynamics(n_state, n_ctrl, [8], activation='sigmoid').double()
    with torch.no_grad():
        for p in dx.parameters():
            p.copy_(0.4*rand(*p.shape))
    base = dict(lqr_iter=60, eps=1e-3, verbose=-1, exit_unconverged=False)

    def solve(rows, **kwargs):
        kw = dict(base, **kwargs)
        cost, dyn = QuadCost(C[:, rows], c[:, rows]), dx
        bounds = dict(u_lower=-width[:, rows], u_upper=width[:, rows])
        if kind == 'bounds':
            kw.update(bounds)
        elif kind == 'module_cost':
            kw.update(u_lower=-1., u_upper=1.)
            cost = QuarticCost(torch.ones(n_sc).double())
        elif kind == 'slew':
            kw.update(bounds, slew_rate_penalty=0.5, prev_ctrl=width[0, rows])
        elif kind == 'slew_linear':
            kw.update(bounds, slew_rate_penalty=0.5, prev_ctrl=width[0, rows])
            F = torch.cat((A, B), 1).expand(T-1, len(rows), n_state, n_sc)
            dyn = LinDx(F + 0.1*C[:-1, rows, :n_state],
                        c[:-1, rows, :n_state])
        elif kind == 'zero_mask':
            kw.update(u_zero_I=(width[:, rows] > 1.2))
        with torch.no_grad():
            return mpc.MPC(n_state, n_ctrl, T, **kw)(x_init[rows], cost, dyn)

    return solve


@pytest.mark.parametrize(
    'kind', ['bounds', 'module_cost', 'slew', 'slew_linear', 'zero_mask'])
def test_examples_stop_one_by_one(kind, lqr_batch_sizes):
    """Every example stops when it has converged, and the iterations that
    are left are only run for the others. An example used to be iterated
    until the whole batch had converged, so its solution depended on what
    else was in the batch."""
    n_batch = 8
    solve = independent_problem(kind, n_batch)
    rows = list(range(n_batch))

    x, u, costs = solve(rows)
    sizes = list(lqr_batch_sizes)
    assert sizes[0] == n_batch and sizes[-1] < n_batch
    assert sorted(sizes, reverse=True) == sizes

    alone = [solve([i]) for i in rows]
    for a, b in zip((x, u), zip(*alone)):
        npt.assert_allclose(a.numpy(), torch.cat(b, 1).numpy(), atol=1e-9)
    npt.assert_allclose(
        costs.numpy(), torch.cat([a[2] for a in alone]).numpy(), atol=1e-9)

    some = [5, 2, 6]
    npt.assert_allclose(solve(some)[1].numpy(), u[:, some].numpy(), atol=1e-9)

    # Without ``vectorize`` the examples stop in the same way, but the batch
    # is never cut down.
    del lqr_batch_sizes[:]
    whole = solve(rows, vectorize=False)
    assert lqr_batch_sizes == [n_batch]*len(sizes)
    for a, b in zip((x, u, costs), whole):
        npt.assert_allclose(a.numpy(), b.numpy(), atol=1e-9)


def test_saturated_solve_stops_when_nothing_moves(lqr_batch_sizes):
    """With every control on its bound a step changes nothing, and neither
    would any later one: the solve stops even if ``eps`` is never reached."""
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    c = c.clone()
    c[:, :, 3:] = 1e3
    x, u, _ = mpc.MPC(
        3, 2, 6, u_lower=-1., u_upper=1., lqr_iter=50, eps=0., verbose=-1,
        exit_unconverged=False)(x_init, QuadCost(C, c), LinDx(F, f))
    assert (u == -1.).all()
    assert len(lqr_batch_sizes) == 2


class DeadOnTheBounds(torch.nn.Module):
    """Dynamics whose derivative with respect to a control is zero when the
    control is on its bound (which is what ``torch.clamp`` gives, depending
    on the version of PyTorch)."""

    def __init__(self, dx, bound):
        super().__init__()
        self.dx, self.bound = dx, bound

    def forward(self, x, u):
        return self.dx(x, torch.nn.functional.hardtanh(
            u, -self.bound, self.bound))


def test_cycling_solve_stops(lqr_batch_sizes, monkeypatch):
    """A control that sits on its bound, where the model says it has no
    effect, is sent back inside; no step that way lowers the cost, so the
    line search takes its smallest one, and the next iteration undoes it.
    An example that alternates between two sets of controls like this has
    nowhere new to go and stops instead of using up ``lqr_iter``."""
    T, n_batch = 10, 8
    x_init, cost, dx, kwargs = pendulum_problem(n_batch, T)
    dx = DeadOnTheBounds(dx, 2.)

    def solve(lqr_iter, **kw):
        del lqr_batch_sizes[:]
        return mpc.MPC(3, 1, T, lqr_iter=lqr_iter, eps=1e-8, **kwargs, **kw)(
            x_init, cost, dx)

    # Which end of its cycle an example returns depends on where the
    # iterations would have run out, so on the parity of ``lqr_iter``.
    for lqr_iter in (30, 31):
        out = solve(lqr_iter)
        assert len(lqr_batch_sizes) < 15

        # Exactly what running all the iterations returns.
        with monkeypatch.context() as m:
            m.setattr(mpc.MPC, '_same_controls', staticmethod(
                lambda u, v: torch.zeros(u.size(1), dtype=torch.bool)))
            ref = solve(lqr_iter)
            assert len(lqr_batch_sizes) == lqr_iter
        for a, b in zip(out, ref):
            npt.assert_allclose(a.numpy(), b.numpy(), rtol=0, atol=1e-12)

        # A cycle is noticed sooner or later depending on round-off, which
        # is not the same without ``vectorize``; the answer is.
        whole = solve(lqr_iter, vectorize=False)
        assert set(lqr_batch_sizes) == {n_batch}
        assert len(lqr_batch_sizes) < 15
        for a, b in zip(out, whole):
            npt.assert_allclose(a.numpy(), b.numpy(), atol=1e-9)


@pytest.mark.parametrize('env', [pendulum.PendulumDx, cartpole.CartpoleDx])
def test_environment_jacobian_on_the_control_bounds(env):
    """The environments saturate their controls with a clamp, whose
    derivative on the bound went from one to zero in newer versions of
    PyTorch. The solver puts controls exactly on their bounds, where they
    then seemed to have no effect on the state."""
    proto = env()
    dx = env(proto.params.double())
    rs = np.random.RandomState(0)
    n = 6
    x = torch.from_numpy(rs.randn(2, n, proto.n_state))
    bound = torch.tensor([proto.lower, proto.upper]*(n//2)).double()
    u = bound.view(1, n, 1).repeat(2, 1, 1)

    solver = mpc.MPC(proto.n_state, 1, 2, grad_method=GradMethods.AUTO_DIFF)
    on_bound, _ = solver.linearize_dynamics(x, u, dx, diff=False)
    inside, _ = solver.linearize_dynamics(x, (1. - 1e-9)*u, dx, diff=False)
    assert on_bound[..., -1].abs().amax(dim=-1).min() > 1e-3
    npt.assert_allclose(on_bound.numpy(), inside.numpy(), atol=1e-6)

    # Outside its bounds a control has no effect.
    outside, _ = solver.linearize_dynamics(x, 1.5*u, dx, diff=False)
    assert (outside[..., -1] == 0).all()
    npt.assert_allclose(dx(x[0], 1.5*u[0]).numpy(), dx(x[0], u[0]).numpy())


def test_saturated_pendulum_is_a_fixed_point(lqr_batch_sizes):
    """Examples whose controls end up on the bounds converge (and are
    differentiated through) instead of iterating until ``lqr_iter``."""
    T, n_batch = 10, 8
    x_init, cost, dx, kwargs = pendulum_problem(n_batch, T)
    x_init = x_init.clone().requires_grad_()
    x, u, _ = mpc.MPC(3, 1, T, lqr_iter=50, eps=1e-6, **kwargs)(
        x_init, cost, dx)
    assert len(lqr_batch_sizes) < 10
    saturated = (u[:-1].abs() == 2.).all(dim=0).squeeze(1)
    assert saturated.sum() >= 4
    # Nothing was detached as unconverged.
    g, = torch.autograd.grad(x[-1].sum(), x_init)
    assert (g.abs().sum(dim=1) > 0).all()


# Box QPs met while solving random control problems, on which pnqp went
# wrong: (H, q, lower, upper, x_init).
NEAR_A_BOUND = (
    [[11.387405417458828, 2.323116312260107],
     [2.323116312260107, 9.547897688628833]],
    [3.131031246587892, -1.1102230246251565e-16],
    [0.0, -0.11761415587924326], [0.6580290993674385, 0.34244244778528443],
    [8.697274531114346e-17, 2.6257358494025004e-17])
TINY_STEP_OUT_OF_THE_BOX = (
    [[5.5637144747500145, 0.9528852507120573, 0.3477556554262782],
     [0.9528852507120573, 1.457397556388326, 2.184803373752113],
     [0.3477556554262782, 2.184803373752113, 18.436327088055315]],
    [0.00011363971710515175, 0.00011791719207154827, 0.00017909923179670884],
    [-0.5619336037261589, 0.0, -0.39310374757155775],
    [1.0380663962738412, 1.6, 1.2068962524284423],
    [-1.7764343782159575e-16, 2.590510159902195e-15, 0.0])


def box_qp(data):
    return [torch.tensor(v, dtype=torch.float64).unsqueeze(0) for v in data]


def test_pnqp_coordinate_within_round_off_of_its_bound():
    """A coordinate that is 1e-16 away from the bound it is pushed against
    was treated as free. No multiple of the clamped Newton step is then
    acceptable, and the example was left with a free set that is wrong (so
    were the feedback gains computed from it, which made converged solves
    jump away) or, with other examples in the batch, was moved off its
    optimum by the steps taken for them."""
    H, q, lower, upper, x_init = box_qp(NEAR_A_BOUND)
    best = box_qp_by_enumeration(H, q, lower, upper)

    x, _, If, _ = pnqp(H, q, lower, upper, x_init=x_init)
    obj = 0.5*util.bquad(x, H) + util.bdot(q, x)
    npt.assert_allclose(obj.numpy(), best.numpy(), atol=1e-12)
    assert If.tolist() == [[0., 1.]]

    # In a batch with an example that needs several iterations.
    H2 = torch.tensor([[[2.9, -0.4], [-0.4, 3.7]]]).double()
    q2 = torch.tensor([[4.6, -1.2]]).double()
    box = torch.tensor([[1., 1.]]).double()
    Hb, qb = torch.cat((H, H2)), torch.cat((q, q2))
    lb, ub = torch.cat((lower, -box)), torch.cat((upper, box))
    xb, _, Ifb, n_iter = pnqp(
        Hb, qb, lb, ub, x_init=torch.cat((x_init, torch.zeros(1, 2).double())))
    assert n_iter >= 2
    obj = 0.5*util.bquad(xb, Hb) + util.bdot(qb, xb)
    npt.assert_allclose(
        obj.numpy(), box_qp_by_enumeration(Hb, qb, lb, ub).numpy(),
        atol=1e-12)
    assert torch.equal(xb[:1], x) and torch.equal(Ifb[:1], If)


def test_pnqp_tiny_newton_step_that_leaves_the_box():
    """pnqp stopped as soon as the Newton step was shorter than 1e-4, and
    only took that step if it stayed in the box. When it did not (a
    coordinate that has to end up on its bound), the answer was off by up
    to 1e-4, and an iLQR solve could stop that far from its optimum."""
    H, q, lower, upper, x_init = box_qp(TINY_STEP_OUT_OF_THE_BOX)
    x, _, If, _ = pnqp(H, q, lower, upper, x_init=x_init)

    # The second coordinate ends on its bound, the others are free.
    free = [0, 2]
    x_ref = torch.zeros(3).double()
    x_ref[free] = torch.linalg.solve(H[0][free][:, free], -q[0, free])
    assert x_ref.abs().max() > 1e-5
    npt.assert_allclose(x[0].numpy(), x_ref.numpy(), atol=1e-12)
    assert If.tolist() == [[1., 0., 1.]]


def bounded_nn_problem(seed, dtype=torch.float64):
    """Random quadratic cost and neural network dynamics, for controls
    bounded by +-0.8: (x_init, cost, dx) with 8 examples, T=4."""
    rs = np.random.RandomState(100 + seed)
    T, n_batch, n_state, n_ctrl = 4, 8, 3, 3
    n_sc = n_state + n_ctrl

    def rand(*shape):
        return torch.from_numpy(rs.randn(*shape))

    x_init = torch.from_numpy(rs.uniform(0.2, 3., (n_batch, 1)))*rand(
        n_batch, n_state)
    C, c = psd(rs, T, n_batch, n_sc, n_sc), rand(T, n_batch, n_sc)
    dx = NNDynamics(n_state, n_ctrl, [6], activation='sigmoid').to(dtype)
    with torch.no_grad():
        for p in dx.parameters():
            p.copy_(0.4*rand(*p.shape))
            p.requires_grad_(False)
    return x_init.to(dtype), QuadCost(C.to(dtype), c.to(dtype)), dx


@pytest.mark.parametrize('seed', range(6))
@pytest.mark.parametrize('linesearch', [1, 10])
def test_bounded_solves_end_on_local_optima(seed, linesearch):
    """With control bounds, examples used to stop short of their optimum,
    wander off after having converged, or never converge at all (see the
    two pnqp tests above). Every example converges, to a point where the
    projected gradient of the true objective vanishes."""
    x_init, cost, dx = bounded_nn_problem(seed)
    T = cost.C.size(0)

    # Raises if an example does not converge.
    x, u, _ = mpc.MPC(
        3, 3, T, u_lower=-0.8, u_upper=0.8, lqr_iter=60, eps=1e-7,
        verbose=-1, exit_unconverged=True,
        max_linesearch_iter=linesearch)(x_init, cost, dx)

    u = u.detach().requires_grad_()
    xt, total = x_init, 0.
    for t in range(T):
        tau = torch.cat((xt, u[t]), 1)
        total = total + 0.5*util.bquad(tau, cost.C[t])
        total = total + util.bdot(tau, cost.c[t])
        xt = dx(xt, u[t])
    grad, = torch.autograd.grad(total.sum(), u)
    residual = u.detach() - (u.detach() - grad).clamp(-0.8, 0.8)
    assert residual.abs().max() < 1e-6*max(1., grad.abs().max().item())


@pytest.mark.parametrize('seed', range(3))
def test_line_search_converges_in_single_precision(seed):
    """The line search compared the total costs of two trajectories, whose
    difference is lost in round-off once the step is small: in single
    precision good steps were rejected at random below about 1e-3 and the
    solve got no further. The change of the cost is now computed from the
    difference between the trajectories, with an allowance for the
    round-off of the states."""
    x_init, cost, dx = bounded_nn_problem(seed, torch.float32)
    x, u, _ = mpc.MPC(
        3, 3, cost.C.size(0), u_lower=-0.8, u_upper=0.8, lqr_iter=60,
        eps=1e-5, verbose=-1, exit_unconverged=True)(x_init, cost, dx)

    ref = mpc.MPC(
        3, 3, cost.C.size(0), u_lower=-0.8, u_upper=0.8, lqr_iter=60,
        eps=1e-9, verbose=-1, exit_unconverged=False, max_linesearch_iter=1)(
        x_init.double(), QuadCost(cost.C.double(), cost.c.double()),
        dx.double())[1]
    npt.assert_allclose(u.numpy(), ref.numpy(), atol=2e-4)


@pytest.mark.parametrize('seed', range(3))
def test_single_precision_gradient_with_controls_on_their_bounds(seed):
    """The backward pass has to agree with the forward pass on which
    controls are on a bound. It tested ``|u - bound| <= 1e-8``, less than
    one unit in the last place in single precision; a control that the
    forward pass treats as clamped while it is a few of those away from its
    bound was differentiated as if it were free."""
    def grad(dtype, **kwargs):
        x_init, cost, dx = bounded_nn_problem(seed, dtype)
        c = cost.c.clone().requires_grad_()
        x, u, _ = mpc.MPC(
            3, 3, cost.C.size(0), u_lower=-0.8, u_upper=0.8, lqr_iter=60,
            verbose=-1, exit_unconverged=False, **kwargs)(
            x_init, QuadCost(cost.C, c), dx)
        g, = torch.autograd.grad((u*u).sum(), c)
        # One row per example.
        return g.double().transpose(0, 1).flatten(1), u.detach()

    ref, u_ref = grad(torch.float64, eps=1e-9, max_linesearch_iter=1)
    assert (u_ref.abs() == 0.8).sum() > 20
    g, _ = grad(torch.float32, eps=1e-5)
    scale = ref.norm(dim=1)
    error = (g - ref).norm(dim=1)/scale.clamp(min=1e-3*scale.median())
    assert error.max() < 1e-3


def test_verbose_log(capsys, monkeypatch):
    monkeypatch.setattr(util, '_seen_tables', [])
    C, c, F, f, x_init = [v.detach() for v in linear_problem()]
    mpc.MPC(3, 2, 6, u_lower=-1., u_upper=1., lqr_iter=5, verbose=1,
            exit_unconverged=False)(x_init, QuadCost(C, c), LinDx(F, f))
    assert 'n_active' in capsys.readouterr().out


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-v']))
