from collections import namedtuple
from types import SimpleNamespace

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from . import util, mpc
from .pnqp import pnqp

LqrBackOut = namedtuple('lqrBackOut', 'n_total_qp_iter')
LqrForOut = namedtuple(
    'lqrForOut',
    'objs full_du_norm alpha_du_norm mean_alphas costs'
)


# Round-off allowed for in the line search, in units in the last place of
# the terms that make up the change of the cost (see ``_cost_change``). The
# states are recomputed through T steps of the dynamics, so this is more
# than the few a single operation gives: with 8, double-precision solves
# still stalled around 1e-9; from 32 on they do not.
NOISE_ULPS = 32


def _get_bound(v, t):
    return v if util.is_number(v) else v[t]


def _on_bounds(u, lower, upper):
    """The controls that are on a bound, to within round-off.

    The tolerance follows the precision: an absolute 1e-8 is less than one
    unit in the last place of a single-precision control of size one, so
    controls that the forward pass had put on their bounds were
    differentiated as if they were free.
    """
    tol = max(1e-8, torch.finfo(u.dtype).eps**0.75)
    return (u <= lower + tol*(1. + abs(lower))) | \
        (u >= upper - tol*(1. + abs(upper)))


def _solve_uu(Qt_uu, Qt_ux, qt_u):
    """Unconstrained gains ``K = -Quu^+ Qux`` and ``k = -Quu^+ qu``.

    An LU solve is used for the examples whose Quu is well conditioned
    (where it agrees with the pseudo-inverse) because the batched SVD behind
    ``pinv`` is orders of magnitude slower; the others fall back to ``pinv``.
    """
    n = Qt_uu.size(-1)
    LU, pivots, _ = torch.linalg.lu_factor_ex(Qt_uu)
    d = LU.diagonal(dim1=-2, dim2=-1).abs()
    rcond = n*torch.finfo(Qt_uu.dtype).eps
    ok = d.min(dim=-1).values > rcond*d.max(dim=-1).values
    if bool(ok.all()):
        Kt = -torch.linalg.lu_solve(LU, pivots, Qt_ux)
        kt = -torch.linalg.lu_solve(LU, pivots, qt_u.unsqueeze(2)).squeeze(2)
        return Kt, kt

    # Rows without a usable factorization are replaced before the solve,
    # which could otherwise fail on them.
    bad = (~ok).nonzero().squeeze(1)
    eye = torch.eye(n, dtype=Qt_uu.dtype, device=Qt_uu.device)
    LU, pivots, _ = torch.linalg.lu_factor_ex(
        Qt_uu.index_copy(0, bad, eye.expand(bad.numel(), n, n)))
    Kt = -torch.linalg.lu_solve(LU, pivots, Qt_ux)
    kt = -torch.linalg.lu_solve(LU, pivots, qt_u.unsqueeze(2)).squeeze(2)
    Qt_uu_inv = torch.linalg.pinv(Qt_uu[bad])
    Kt = Kt.index_copy(0, bad, -util.mm(Qt_uu_inv, Qt_ux[bad]))
    kt = kt.index_copy(0, bad, util.mv(-Qt_uu_inv, qt_u[bad]))
    return Kt, kt


def _lqr_backward(cfg, C, c, F, f, u):
    """Riccati recursion: returns the feedback gains (in reverse time order)."""
    n_state, n_ctrl, T = cfg.n_state, cfg.n_ctrl, cfg.T
    u_zero_I = cfg.u_zero_I

    Ks = []
    ks = []
    prev_kt = None
    n_total_qp_iter = 0
    Vtp1 = vtp1 = None
    for t in range(T-1, -1, -1):
        if t == T-1:
            Qt = C[t]
            qt = c[t]
        else:
            Ft = F[t]
            Ft_T = Ft.transpose(1, 2)
            Ft_T_V = util.mm(Ft_T, Vtp1)
            Qt = C[t] + util.mm(Ft_T_V, Ft)
            if f is None or f.nelement() == 0:
                qt = c[t] + util.mv(Ft_T, vtp1)
            else:
                qt = c[t] + util.mv(Ft_T_V, f[t]) + util.mv(Ft_T, vtp1)

        Qt_xx = Qt[:, :n_state, :n_state]
        Qt_xu = Qt[:, :n_state, n_state:]
        Qt_ux = Qt[:, n_state:, :n_state]
        Qt_uu = Qt[:, n_state:, n_state:]
        qt_x = qt[:, :n_state]
        qt_u = qt[:, n_state:]

        if cfg.u_lower is None:
            if n_ctrl == 1 and u_zero_I is None:
                Kt = -(1./Qt_uu)*Qt_ux
                kt = -(1./Qt_uu.squeeze(2))*qt_u
            elif u_zero_I is None:
                Kt, kt = _solve_uu(Qt_uu, Qt_ux, qt_u)
            else:
                # Solve with zero constraints on the active controls.
                I = u_zero_I[t].bool()
                free = ~I

                qt_u_ = qt_u.masked_fill(I, 0.)
                Qt_uu_ = Qt_uu.masked_fill(
                    ~(free.unsqueeze(2) & free.unsqueeze(1)), 0.)
                Qt_uu_ = Qt_uu_ + torch.diag_embed(1e-8*I.to(Qt_uu.dtype))
                Qt_ux_ = Qt_ux.masked_fill(I.unsqueeze(2), 0.)

                if n_ctrl == 1:
                    Kt = -(1./Qt_uu_)*Qt_ux_
                    kt = -(1./Qt_uu.squeeze(2))*qt_u_
                else:
                    Qt_uu_LU_ = util.lu_factor(Qt_uu_)
                    Kt = -torch.linalg.lu_solve(*Qt_uu_LU_, Qt_ux_)
                    kt = -torch.linalg.lu_solve(
                        *Qt_uu_LU_, qt_u_.unsqueeze(2)).squeeze(2)
        else:
            assert cfg.delta_space
            lb = _get_bound(cfg.u_lower, t) - u[t]
            ub = _get_bound(cfg.u_upper, t) - u[t]
            if cfg.delta_u is not None:
                lb = lb.clamp(min=-cfg.delta_u)
                ub = ub.clamp(max=cfg.delta_u)
            kt, Qt_uu_free_LU, If, n_qp_iter = pnqp(
                Qt_uu, qt_u, lb, ub,
                x_init=prev_kt, n_iter=20)
            if cfg.verbose > 1:
                print('  + n_qp_iter: ', n_qp_iter+1)
            n_total_qp_iter += 1+n_qp_iter
            prev_kt = kt
            Qt_ux_ = Qt_ux.masked_fill((If == 0).unsqueeze(2), 0.)
            if n_ctrl == 1:
                # Bad naming, Qt_uu_free_LU is not the LU in this case.
                Kt = -((1./Qt_uu_free_LU)*Qt_ux_)
            else:
                Kt = -torch.linalg.lu_solve(*Qt_uu_free_LU, Qt_ux_)

        Kt_T = Kt.transpose(1, 2)

        Ks.append(Kt)
        ks.append(kt)

        Kt_T_Quu = util.mm(Kt_T, Qt_uu)
        Vtp1 = Qt_xx + util.mm(Qt_xu, Kt) + util.mm(Kt_T, Qt_ux) + \
            util.mm(Kt_T_Quu, Kt)
        vtp1 = qt_x + util.mv(Qt_xu, kt) + util.mv(Kt_T, qt_u) + \
            util.mv(Kt_T_Quu, kt)

    return Ks, ks, n_total_qp_iter


def _rollout(cfg, x_init, Ks, ks, x, u, alphas):
    """Apply the feedback policy with step sizes ``alphas`` and roll it out
    through the true dynamics.

    ``alphas`` is [n_batch] or [n_cand, n_batch]; in the second case every
    candidate is rolled out in the same pass (as n_cand*n_batch rows for a
    dynamics module) and the outputs get a leading candidate dimension
    after the time dimension.
    """
    T = cfg.T
    true_cost, true_dynamics = cfg.true_cost, cfg.true_dynamics
    u_zero_I = cfg.u_zero_I
    delta_u = cfg.delta_u
    lead = alphas.shape
    alphas = alphas.unsqueeze(-1)

    lin_dx = isinstance(true_dynamics, mpc.LinDx)
    if lin_dx:
        dyn_F, dyn_f = true_dynamics.F, true_dynamics.f
        if dyn_f is not None and dyn_f.nelement() == 0:
            dyn_f = None

    new_u = []
    new_x = [x_init.expand(*lead, -1)]
    dxt = torch.zeros_like(new_x[0])
    for t in range(T):
        t_rev = T-1-t
        new_xt = new_x[t]
        new_ut = util.mv(Ks[t_rev], dxt) + u[t] + alphas*ks[t_rev]

        if u_zero_I is not None:
            new_ut = new_ut.masked_fill(u_zero_I[t].bool(), 0.)

        if cfg.u_lower is not None:
            lb = _get_bound(cfg.u_lower, t)
            ub = _get_bound(cfg.u_upper, t)

            if delta_u is not None:
                lb = util.clamp(u[t] - delta_u, lb, None)
                ub = util.clamp(u[t] + delta_u, None, ub)
            new_ut = util.clamp(new_ut, lb, ub)
        new_u.append(new_ut)

        if t < T-1:
            if lin_dx:
                new_xtp1 = util.mv(dyn_F[t], torch.cat((new_xt, new_ut), -1))
                if dyn_f is not None:
                    new_xtp1 = new_xtp1 + dyn_f[t]
            else:
                new_xtp1 = true_dynamics(
                    new_xt.reshape(-1, new_xt.size(-1)),
                    new_ut.reshape(-1, new_ut.size(-1)),
                ).view(*lead, -1)

            new_x.append(new_xtp1)
            dxt = new_xtp1 - x[t+1]

    return torch.stack(new_x), torch.stack(new_u)


def _cost_change(cfg, x, u):
    """Returns ``(change, noise)``: ``change(new_x, new_u)`` is by how much
    the true cost of every example differs from its cost on the current
    trajectory ``(x, u)``, and ``noise`` is how much of that can be
    round-off.

    For a quadratic cost the change is computed from the difference
    between the trajectories, ``d.(C tau + c) + 0.5 d^T C d``, and not as
    the difference of two total costs, which is lost in round-off once the
    step is small. What is left is the round-off of the states themselves
    (they are recomputed through the dynamics), a few units in the last
    place of every coordinate; ``noise`` bounds its effect on the change.
    A line search that takes a change below the noise for an increase
    rejects good steps at random and keeps the solver from converging any
    further (at steps around 1e-3 in single precision).
    """
    T = cfg.T
    xu = torch.cat((x, u), 2)
    ulp = torch.finfo(xu.dtype).eps

    if isinstance(cfg.true_cost, mpc.QuadCost):
        C = util.get_data_maybe(cfg.true_cost.C)[:T]
        c = util.get_data_maybe(cfg.true_cost.c)[:T]
        # Only the symmetric part of C enters the cost.
        C = 0.5*(C + C.transpose(-1, -2))
        slope = util.mv(C, xu) + c

        def change(new_x, new_u):
            new_xu = torch.cat((new_x, new_u), -1)
            if new_xu.dim() == 4:
                # A leading dimension of line-search candidates.
                d = new_xu - xu.unsqueeze(1)
                return util.dot(d, slope.unsqueeze(1) + 0.5*util.mv(
                    C.unsqueeze(1), d)).sum(dim=0)
            d = new_xu - xu
            return util.dot(d, slope + 0.5*util.mv(C, d)).sum(dim=0)

        noise = NOISE_ULPS*ulp*(slope.abs()*xu.abs()).sum(dim=-1).sum(dim=0)
    else:
        # Any other cost can only be evaluated and subtracted. No allowance
        # is made there: even two units in the last place of the totals
        # let steps through that do not lower the cost, late in a solve
        # that converges slowly.
        old_cost = util.traj_cost(
            T, xu, cfg.true_cost, cfg.vectorize).sum(dim=0)
        noise = torch.zeros_like(old_cost)

        def change(new_x, new_u):
            return util.traj_cost(
                T, torch.cat((new_x, new_u), -1), cfg.true_cost,
                cfg.vectorize).sum(dim=0) - old_cost

    return change, noise


def _du_norm(u, new_u):
    """Norm of the change of the controls of every example: [n_batch]."""
    return (u-new_u).transpose(0, 1).reshape(u.size(1), -1).norm(2, 1)


def _lqr_forward(cfg, x_init, C, c, F, f, Ks, ks, x, u):
    """Roll the new controls out through the true dynamics with a
    backtracking line search on the true cost.

    Every example takes the first step size ``decay**k`` (k = 0, 1, ...)
    that does not increase its cost (by more than round-off, see
    ``_cost_change``), or the smallest one tried if none does. The first
    two candidates are evaluated one after the other; the
    remaining ones are evaluated together as extra batch rows when
    ``cfg.vectorize`` is set, which gives the same result as trying them
    sequentially.

    A step whose cost is not finite (the dynamics diverged or returned
    NaNs) is never accepted: an example without any finite candidate keeps
    its current trajectory, so one bad example cannot poison the batch.
    """
    n_batch = C.size(1)
    n_ls = cfg.max_linesearch_iter
    decay = cfg.linesearch_decay

    # Currently unimplemented:
    assert not ((cfg.delta_u is not None) and (cfg.u_lower is None))

    change, noise = _cost_change(cfg, x, u)

    alphas = torch.ones(n_batch, dtype=C.dtype, device=C.device)
    new_x, new_u = _rollout(cfg, x_init, Ks, ks, x, u, alphas)
    full_du_norm = _du_norm(u, new_u)

    # ``~(a <= b)`` rather than ``a > b`` so that NaN costs count as failures.
    fail = ~(change(new_x, new_u) <= noise)
    k = 1
    while k < n_ls and bool(fail.any()):
        n_left = n_ls - k
        if cfg.vectorize and k >= 2 and n_left > 1:
            # Candidate step sizes decay**k, ..., decay**(n_ls-1).
            cand = [alphas.new_ones(())]
            for _ in range(n_ls-1):
                cand.append(cand[-1]*decay)
            cand = torch.stack(cand[k:])
            c_x, c_u = _rollout(
                cfg, x_init, Ks, ks, x, u,
                cand.unsqueeze(1).expand(n_left, n_batch))
            ok = change(c_x, c_u) <= noise
            first = torch.where(
                ok.any(dim=0), ok.int().argmax(dim=0),
                torch.full((n_batch,), n_left-1, device=C.device))
            b = torch.arange(n_batch, device=C.device)
            t_x, t_u, t_ok = c_x[:, first, b], c_u[:, first, b], ok[first, b]
            t_alphas = cand[first]
            k = n_ls
        else:
            t_alphas = torch.where(fail, alphas*decay, alphas)
            t_x, t_u = _rollout(cfg, x_init, Ks, ks, x, u, t_alphas)
            t_ok = change(t_x, t_u) <= noise
            k += 1

        I = fail.unsqueeze(0).unsqueeze(2)
        new_x = torch.where(I, t_x, new_x)
        new_u = torch.where(I, t_u, new_u)
        alphas = torch.where(fail, t_alphas, alphas)
        fail = fail & ~t_ok

    objs = util.traj_cost(
        cfg.T, torch.cat((new_x, new_u), 2), cfg.true_cost, cfg.vectorize)
    cost = objs.sum(dim=0)

    # Examples left with a non-finite cost stay where they were.
    bad = ~torch.isfinite(cost)
    if bool(bad.any()):
        I = bad.unsqueeze(0).unsqueeze(2)
        new_x = torch.where(I, x, new_x)
        new_u = torch.where(I, u, new_u)
        old_objs = util.traj_cost(
            cfg.T, torch.cat((x, u), 2), cfg.true_cost, cfg.vectorize)
        objs = torch.where(bad.unsqueeze(0), old_objs, objs)
        cost = torch.where(bad, old_objs.sum(dim=0), cost)
        alphas = torch.where(bad, torch.zeros_like(alphas), alphas)
        full_du_norm = torch.where(
            bad, torch.full_like(full_du_norm, float('inf')), full_du_norm)

    alpha_du_norm = _du_norm(u, new_u)

    return new_x, new_u, LqrForOut(
        objs, full_du_norm,
        alpha_du_norm,
        torch.mean(alphas),
        cost
    )


def _lqr_solve(cfg, x_init, C, c, F, f):
    """One box-constrained LQR solve around ``cfg.current_x/current_u``."""
    assert cfg.delta_space
    current_x, current_u = cfg.current_x, cfg.current_u
    assert current_x is not None
    assert current_u is not None

    # Taylor-expand the objective to do the backward pass in
    # the delta space.
    xu = torch.cat((current_x, current_u), 2)
    c_back = util.mv(C[:cfg.T], xu) + c[:cfg.T]

    Ks, ks, n_total_qp_iter = _lqr_backward(cfg, C, c_back, F, None, current_u)
    new_x, new_u, for_out = _lqr_forward(
        cfg, x_init, C, c, F, f, Ks, ks, current_x, current_u)
    return new_x, new_u, n_total_qp_iter, for_out


class LQRStepFn(Function):
    """Attaches the LQR solution ``(x, u)`` to the autograd graph.

    The forward pass is the identity on the already-computed solution; the
    backward pass differentiates through the fixed point of the LQR problem
    by solving one more (zero-constrained) LQR problem, as described in
    Section 4 of the Differentiable MPC paper.

    This is a single module-level ``Function``: nothing is created per solve,
    so repeated solves do not accumulate classes or tensors.
    """

    @staticmethod
    def forward(ctx, x_init, C, c, F, f, x, u, dims, u_lower, u_upper,
                vectorize=True):
        ctx.dims = dims
        ctx.vectorize = vectorize
        ctx.u_lower, ctx.u_upper = u_lower, u_upper
        ctx.has_f = f is not None
        new_x, new_u = x.clone(), u.clone()
        saved = [x_init, C, c, F, new_x, new_u]
        if ctx.has_f:
            saved.append(f)
        ctx.save_for_backward(*saved)
        return new_x, new_u

    @staticmethod
    @once_differentiable
    def backward(ctx, dl_dx, dl_du):
        n_state, n_ctrl, T = ctx.dims
        x_init, C, c, F, new_x, new_u = ctx.saved_tensors[:6]
        u_lower, u_upper = ctx.u_lower, ctx.u_upper

        if dl_dx is None:
            dl_dx = torch.zeros_like(new_x)
        if dl_du is None:
            dl_du = torch.zeros_like(new_u)
        r = torch.cat((dl_dx, dl_du), 2)

        if u_lower is None or (
                util.is_number(u_lower) and util.is_number(u_upper) and
                u_lower == -float('inf') and u_upper == float('inf')):
            I = None
        else:
            I = _on_bounds(new_u, u_lower, u_upper)

        # Differentiating the fixed point amounts to solving one more LQR
        # problem with the same quadratic/linear terms, the incoming
        # gradient as the linear cost, and the active controls fixed at zero.
        cfg = SimpleNamespace(
            n_state=n_state, n_ctrl=n_ctrl, T=T,
            u_lower=None, u_upper=None, u_zero_I=I, delta_u=None,
            linesearch_decay=0.2, max_linesearch_iter=10,
            true_cost=mpc.QuadCost(C, -r), true_dynamics=mpc.LinDx(F, None),
            delta_space=True, verbose=-1, vectorize=ctx.vectorize,
            current_x=torch.zeros_like(new_x),
            current_u=torch.zeros_like(new_u),
        )
        dx, du, _, _ = _lqr_solve(
            cfg, torch.zeros_like(x_init), C, -r, F, None)

        dxu = torch.cat((dx, du), 2)
        xu = torch.cat((new_x, new_u), 2)

        dC = torch.zeros_like(C)
        dC[:T] = -0.5*(dxu.unsqueeze(3)*xu.unsqueeze(2) +
                       xu.unsqueeze(3)*dxu.unsqueeze(2))
        dc = torch.zeros_like(c)
        dc[:T] = -dxu

        Fx_T = F[:, :, :, :n_state].transpose(2, 3)

        lams = util.mv(C[:T, :, :n_state, :], xu) + c[:T, :, :n_state]
        dlams = util.mv(C[:T, :, :n_state, :], dxu) - r[:, :, :n_state]
        lams, dlams = list(lams.unbind(0)), list(dlams.unbind(0))
        for t in range(T-2, -1, -1):
            lams[t] = lams[t] + util.mv(Fx_T[t], lams[t+1])
            dlams[t] = dlams[t] + util.mv(Fx_T[t], dlams[t+1])
        lams, dlams = torch.stack(lams), torch.stack(dlams)

        dF = torch.zeros_like(F)
        dF[:T-1] = -(dlams[1:].unsqueeze(3)*xu[:-1].unsqueeze(2) +
                     lams[1:].unsqueeze(3)*dxu[:-1].unsqueeze(2))

        df = None
        if ctx.has_f:
            f = ctx.saved_tensors[6]
            df = torch.zeros_like(f)
            df[:T-1] = -dlams[1:]

        dx_init = -dlams[0]

        return dx_init, dC, dc, dF, df, None, None, None, None, None, None


def LQRStep(n_state,
            n_ctrl,
            T,
            u_lower=None,
            u_upper=None,
            u_zero_I=None,
            delta_u=None,
            linesearch_decay=0.2,
            max_linesearch_iter=10,
            true_cost=None,
            true_dynamics=None,
            delta_space=True,
            current_x=None,
            current_u=None,
            verbose=0,
            back_eps=1e-3,
            no_op_forward=False,
            vectorize=True):
    """A single step of the box-constrained iLQR solver.

    Returns a callable ``step(x_init, C, c, F, f=None)``.

        Required Args:
            n_state, n_ctrl, T
            x_init: The initial state [n_batch, n_state]

        Optional Args:
            u_lower, u_upper: The lower- and upper-bounds on the controls.
                These can either be scalars or shaped as [T, n_batch, n_ctrl]
            no_op_forward: Do not solve anything, just make
                ``current_x, current_u`` differentiable with respect to
                the inputs of the step.
            vectorize: Evaluate line-search candidates as extra batch rows
                (see ``MPC``).

    With ``no_op_forward=False`` the step returns
    ``(new_x, new_u, n_total_qp_iter, costs, full_du_norm, mean_alphas)``;
    only ``new_x`` and ``new_u`` are differentiable.
    """
    cfg = SimpleNamespace(
        n_state=n_state, n_ctrl=n_ctrl, T=T,
        u_lower=u_lower, u_upper=u_upper, u_zero_I=u_zero_I,
        delta_u=delta_u, linesearch_decay=linesearch_decay,
        max_linesearch_iter=max_linesearch_iter,
        true_cost=true_cost, true_dynamics=true_dynamics,
        delta_space=delta_space, current_x=current_x, current_u=current_u,
        verbose=verbose, vectorize=vectorize,
    )

    def attach(x_init, C, c, F, f, x, u):
        return LQRStepFn.apply(
            x_init, C, c, F, f, x, u, (n_state, n_ctrl, T), u_lower, u_upper,
            vectorize)

    def lqr_step(x_init, C, c, F, f=None):
        if f is not None and f.nelement() == 0:
            f = None

        if no_op_forward:
            return attach(x_init, C, c, F, f, current_x, current_u)

        with torch.no_grad():
            new_x, new_u, n_total_qp_iter, for_out = _lqr_solve(
                cfg, x_init, C, c, F, f)

        if torch.is_grad_enabled() and any(
                v is not None and v.requires_grad
                for v in (x_init, C, c, F, f)):
            new_x, new_u = attach(x_init, C, c, F, f, new_x, new_u)

        return new_x, new_u, torch.Tensor([n_total_qp_iter]), \
            for_out.costs, for_out.full_du_norm, for_out.mean_alphas

    return lqr_step
