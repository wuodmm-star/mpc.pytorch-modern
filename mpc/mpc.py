import warnings
from collections import namedtuple
from enum import Enum

import torch
from torch.autograd import Function
from torch.nn import Module

from . import util
from .pnqp import pnqp
from .lqr_step import LQRStep, NOISE_ULPS
from .dynamics import CtrlPassthroughDynamics


QuadCost = namedtuple('QuadCost', 'C c')
LinDx = namedtuple('LinDx', 'F f')

# https://stackoverflow.com/questions/11351032
QuadCost.__new__.__defaults__ = (None,) * len(QuadCost._fields)
LinDx.__new__.__defaults__ = (None,) * len(LinDx._fields)


class GradMethods(Enum):
    AUTO_DIFF = 1
    FINITE_DIFF = 2
    ANALYTIC = 3
    ANALYTIC_CHECK = 4


class UnconvergedError(RuntimeError, AssertionError):
    """Raised with ``exit_unconverged=True`` when iLQR misses a fixed point.

    Also an ``AssertionError`` because earlier releases used ``assert False``.
    """


class SlewRateCost(Module):
    """Hacky way of adding the slew rate penalty to costs."""
    # TODO: It would be cleaner to update this to just use the slew
    # rate penalty instead of # slew_C
    def __init__(self, cost, slew_C, n_state, n_ctrl):
        super().__init__()
        self.cost = cost
        self.slew_C = slew_C
        self.n_state = n_state
        self.n_ctrl = n_ctrl

    def forward(self, tau):
        true_tau = tau[:, self.n_ctrl:]
        true_cost = self.cost(true_tau)
        # The slew constraints are time-invariant.
        slew_cost = 0.5 * util.bquad(tau, self.slew_C[0])
        return true_cost + slew_cost

    def grad_input(self, x, u):
        raise NotImplementedError("Implement grad_input")


class MPC(Module):
    """A differentiable box-constrained iLQR solver.

    This provides a differentiable solver for the following box-constrained
    control problem with a quadratic cost (defined by C and c) and
    non-linear dynamics (defined by f):

        min_{tau={x,u}} sum_t 0.5 tau_t^T C_t tau_t + c_t^T tau_t
                        s.t. x_{t+1} = f(x_t, u_t)
                            x_0 = x_init
                            u_lower <= u <= u_upper

    This implements the Control-Limited Differential Dynamic Programming
    paper with a first-order approximation to the non-linear dynamics:
    https://homes.cs.washington.edu/~todorov/papers/TassaICRA14.pdf

    Some of the notation here is from Sergey Levine's notes:
    http://rll.berkeley.edu/deeprlcourse/f17docs/lecture_8_model_based_planning.pdf

    The solver runs on whatever device and dtype ``x_init`` lives on: pass
    CUDA tensors (and a dynamics module that has been moved to the GPU) to
    solve the whole batch on the GPU.

    Required Args:
        n_state, n_ctrl, T

    Optional Args:
        u_lower, u_upper: The lower- and upper-bounds on the controls.
            These can either be scalars or shaped as [T, n_batch, n_ctrl]
        fd_eps: Step of the central differences of GradMethods.FINITE_DIFF.
            Defaults to 1e-4 in double precision and to 3e-3 in single
            precision, where 1e-4 is dominated by round-off.
        u_init: The initial control sequence, useful for warm-starting:
            [T, n_batch, n_ctrl]
        lqr_iter: The number of LQR iterations to perform.
        grad_method: The method to compute the Jacobian of the dynamics.
            GradMethods.ANALYTIC: Use a manually-defined Jacobian.
                + Fast and accurate, use this if possible
            GradMethods.AUTO_DIFF: Use PyTorch's autograd.
                + Slower: one backward pass per state dimension
            GradMethods.FINITE_DIFF: Use central finite differences
                + Inaccurate
        delta_u (float): The amount each component of the controls
            is allowed to change in each LQR iteration.
        verbose (int):
            -1: No output or warnings
             0: Warnings
            1+: Detailed iteration info
        eps: Termination threshold, on the norm of the full control
             step (without line search). Every example of the batch
             stops as soon as its own step is shorter than this, whatever
             the others do; lower it for more accurate solutions.
        back_eps: `eps` value to use in the backwards pass.
        n_batch: Inferred from the inputs when not given.
        linesearch_decay (float): Multiplicative decay factor for the
            line search.
        max_linesearch_iter (int): Can be used to disable the line search
            if 1 is used for some problems the line search can
            be harmful.
        exit_unconverged: Raise ``UnconvergedError`` if a fixed point is
            not reached (only checked when ``detach_unconverged`` is set).
        detach_unconverged: Detach examples from the graph that do
            not hit a fixed point so they are not differentiated through.
        backprop: Allow the solver to be differentiated through. With
            ``backprop=False`` the solution is returned detached, which
            skips the differentiable linearization and is faster.
        slew_rate_penalty (float): Penalty term applied to
            ||u_t - u_{t+1}||_2^2 in the objective.
        prev_ctrl: The previous nominal control sequence to initialize
            the solver with.
        not_improved_lim: The number of iterations in a row an example
            is allowed without improving its objective before it stops.
        best_cost_eps: Absolute threshold for the best cost
            to be updated (on top of the round-off of the cost itself,
            which is larger than the default in single precision once
            the costs are in the hundreds).
        vectorize: Trade Python loops for larger batches: the candidate
            step sizes of the line search and the rows of the AUTO_DIFF /
            FINITE_DIFF Jacobians (for all time steps) are evaluated as
            extra batch rows in a single call. This is what makes the
            solver fast, in particular on the GPU. It requires the
            dynamics (and cost) modules to treat rows independently and
            to accept any number of rows, which GradMethods.ANALYTIC
            requires as well. Examples that have stopped are also left
            out of the iterations that remain for the others. Set to
            False if a module only works with exactly ``n_batch`` rows.

    Returns ``(x, u, costs)`` with ``x: [T, n_batch, n_state]``,
    ``u: [T, n_batch, n_ctrl]`` and the (detached) objective values
    ``costs: [n_batch]``.
    """

    def __init__(
            self, n_state, n_ctrl, T,
            u_lower=None, u_upper=None,
            u_zero_I=None,
            u_init=None,
            lqr_iter=10,
            grad_method=GradMethods.ANALYTIC,
            delta_u=None,
            verbose=0,
            eps=1e-7,
            back_eps=1e-7,
            n_batch=None,
            linesearch_decay=0.2,
            max_linesearch_iter=10,
            exit_unconverged=True,
            detach_unconverged=True,
            backprop=True,
            slew_rate_penalty=None,
            prev_ctrl=None,
            not_improved_lim=5,
            best_cost_eps=1e-4,
            vectorize=True,
            fd_eps=None,
    ):
        super().__init__()

        if (u_lower is None) != (u_upper is None):
            raise ValueError('u_lower and u_upper must be given together.')
        if delta_u is not None and u_lower is None:
            # A trust region on the controls without box constraints.
            u_lower, u_upper = -float('inf'), float('inf')
        if max_linesearch_iter <= 0:
            raise ValueError('max_linesearch_iter must be positive.')

        self.n_state = n_state
        self.n_ctrl = n_ctrl
        self.T = T
        self.u_lower = self._prepare_bound(u_lower)
        self.u_upper = self._prepare_bound(u_upper)
        self.u_zero_I = util.detach_maybe(u_zero_I)
        self.u_init = util.detach_maybe(u_init)
        self.lqr_iter = lqr_iter
        self.grad_method = grad_method
        self.delta_u = delta_u
        self.verbose = verbose
        self.eps = eps
        self.back_eps = back_eps
        self.n_batch = n_batch
        self.linesearch_decay = linesearch_decay
        self.max_linesearch_iter = max_linesearch_iter
        self.exit_unconverged = exit_unconverged
        self.detach_unconverged = detach_unconverged
        self.backprop = backprop
        self.not_improved_lim = not_improved_lim
        self.best_cost_eps = best_cost_eps
        self.vectorize = vectorize
        self.fd_eps = fd_eps

        self.slew_rate_penalty = slew_rate_penalty
        self.prev_ctrl = prev_ctrl

    @staticmethod
    def _prepare_bound(v):
        if v is None:
            return None
        if util.is_number(v):
            return float(v)
        return util.detach_maybe(v)

    @staticmethod
    def _like(v, ref):
        """Move a tensor argument to the device/dtype the solve runs on."""
        if torch.is_tensor(v) and (v.device != ref.device or
                                   (v.is_floating_point() and v.dtype != ref.dtype)):
            return v.to(device=ref.device, dtype=ref.dtype) \
                if v.is_floating_point() else v.to(ref.device)
        return v

    def forward(self, x_init, cost, dx):
        # QuadCost.C: [T, n_batch, n_tau, n_tau]
        # QuadCost.c: [T, n_batch, n_tau]
        if not isinstance(cost, (QuadCost, Module, Function)):
            raise TypeError('cost must be a QuadCost or a Module.')
        if not isinstance(dx, (LinDx, Module, Function)):
            raise TypeError('dx must be a LinDx or a Module.')
        if x_init.ndimension() != 2:
            raise ValueError('x_init must be shaped as [n_batch, n_state].')

        if self.n_batch is not None:
            n_batch = self.n_batch
        elif isinstance(cost, QuadCost) and cost.C.ndimension() == 4:
            n_batch = cost.C.size(1)
        else:
            n_batch = x_init.size(0)

        if isinstance(cost, QuadCost):
            C, c = cost
            if C.ndimension() == 2:
                # Add the time and batch dimensions.
                C = C.unsqueeze(0).unsqueeze(0).expand(
                    self.T, n_batch, self.n_state+self.n_ctrl, -1)
            elif C.ndimension() == 3:
                # Add the batch dimension.
                C = C.unsqueeze(1).expand(
                    self.T, n_batch, self.n_state+self.n_ctrl, -1)

            if c.ndimension() == 1:
                # Add the time and batch dimensions.
                c = c.unsqueeze(0).unsqueeze(0).expand(self.T, n_batch, -1)
            elif c.ndimension() == 2:
                # Add the batch dimension.
                c = c.unsqueeze(1).expand(self.T, n_batch, -1)

            if C.ndimension() != 4 or c.ndimension() != 3:
                raise ValueError('Unexpected QuadCost shape.')
            self._check_like(x_init, **{'cost.C': C, 'cost.c': c})
            cost = QuadCost(C, c)

        if isinstance(dx, LinDx):
            F, f = dx
            n_sc = self.n_state + self.n_ctrl
            if F.ndimension() == 2:
                # Add the time and batch dimensions.
                F = F.unsqueeze(0).unsqueeze(0).expand(
                    self.T-1, n_batch, self.n_state, n_sc)
            elif F.ndimension() == 3:
                # Add the batch dimension.
                F = F.unsqueeze(1).expand(
                    self.T-1, n_batch, self.n_state, n_sc)
            if f is not None and f.nelement() > 0:
                if f.ndimension() == 1:
                    f = f.unsqueeze(0).unsqueeze(0).expand(
                        self.T-1, n_batch, self.n_state)
                elif f.ndimension() == 2:
                    f = f.unsqueeze(1).expand(self.T-1, n_batch, self.n_state)
                if f.ndimension() != 3:
                    raise ValueError('Unexpected LinDx.f shape.')
            if F.ndimension() != 4:
                raise ValueError('Unexpected LinDx.F shape.')
            self._check_like(x_init, **{'dx.F': F, 'dx.f': f})
            dx = LinDx(F, f)

        if x_init.size(0) != n_batch:
            raise ValueError(
                'x_init has batch size {} but n_batch is {}.'.format(
                    x_init.size(0), n_batch))

        if self.u_init is None:
            u = torch.zeros(self.T, n_batch, self.n_ctrl,
                            dtype=x_init.dtype, device=x_init.device)
        else:
            u = self.u_init
            if u.ndimension() == 2:
                u = u.unsqueeze(1).expand(self.T, n_batch, -1).clone()
            u = u.to(device=x_init.device, dtype=x_init.dtype)

        if self.verbose > 0:
            print('Initial mean(cost): {:.4e}'.format(
                torch.mean(util.get_cost(
                    self.T, u, cost, dx, x_init=x_init
                )).item()
            ))

        best_x = best_u = best_costs = best_du_norm = None

        # The iLQR iterations only search for the fixed point; it is made
        # differentiable afterwards, so nothing here needs a graph.
        #
        # Every example stops on its own: when its full step is shorter
        # than ``eps``, when its cost has not improved for
        # ``not_improved_lim`` iterations, or when it can no longer get
        # anywhere new: a step that leaves its controls as they were, or
        # that brings them back to what they were one step earlier, would
        # be repeated for ever. With ``vectorize`` the remaining
        # iterations are solved for the other examples only; without it
        # they are solved for the whole batch (which the modules may need)
        # and an example that has stopped ignores the result.
        dev = x_init.device
        active = torch.ones(n_batch, dtype=torch.bool, device=dev)
        n_not_improved = torch.ones(n_batch, dtype=torch.long, device=dev)
        n_active, rows = n_batch, None
        with torch.no_grad():
            u = util.detach_maybe(u)
            x = u_before = None
            for i in range(self.lqr_iter):
                if i == 0:
                    x = util.get_traj(self.T, u, x_init=x_init, dynamics=dx)
                # Later iterations reuse the rollout of the previous step.

                if rows is None:
                    x_s, u_s, x_init_s, cost_s, dx_s = x, u, x_init, cost, dx
                else:
                    x_s, u_s, x_init_s = x[:, rows], u[:, rows], x_init[rows]
                    cost_s, dx_s = cost, dx
                    if isinstance(cost, QuadCost):
                        cost_s = QuadCost(cost.C[:, rows], cost.c[:, rows])
                    if isinstance(dx, LinDx):
                        dx_s = LinDx(dx.F[:, rows], None if dx.f is None or
                                     dx.f.nelement() == 0 else dx.f[:, rows])

                # Linearize the dynamics around the current trajectory.
                if isinstance(dx_s, LinDx):
                    F, f = dx_s.F, dx_s.f
                else:
                    F, f = self.linearize_dynamics(x_s, u_s, dx_s, diff=False)

                if isinstance(cost_s, QuadCost):
                    C, c = cost_s.C, cost_s.c
                else:
                    C, c, _ = self.approximate_cost(
                        x_s, u_s, cost_s, diff=False)

                (new_x, new_u, n_total_qp_iter, costs, full_du_norm,
                 mean_alphas) = self.solve_lqr_subproblem(
                    x_init_s, C, c, F, f, cost_s, dx_s, x_s, u_s,
                    rows=rows, n_full=n_batch)

                assert new_x.ndimension() == 3
                assert new_u.ndimension() == 3

                if rows is not None:
                    # Back to the full batch; the other examples keep
                    # what they have.
                    new_x = x.index_copy(1, rows, new_x)
                    new_u = u.index_copy(1, rows, new_u)
                    costs = best_costs.index_copy(0, rows, costs)
                    full_du_norm = best_du_norm.index_copy(
                        0, rows, full_du_norm)
                elif n_active < n_batch:
                    A = active.unsqueeze(0).unsqueeze(2)
                    new_x = torch.where(A, new_x, x)
                    new_u = torch.where(A, new_u, u)
                    costs = torch.where(active, costs, best_costs)
                    full_du_norm = torch.where(
                        active, full_du_norm, best_du_norm)
                stuck = self._same_controls(new_u, u)
                back = None
                if u_before is not None:
                    back = active & ~stuck & self._same_controls(
                        new_u, u_before)
                    stuck = stuck | back
                x_last, u_last, u_before = x, u, u
                x, u = new_x, new_u

                if best_x is None:
                    best_x, best_u = x, u
                    best_costs, best_du_norm = costs, full_du_norm
                else:
                    improved = active & (costs <= self._near(best_costs))
                    I = improved.unsqueeze(0).unsqueeze(2)
                    best_x = torch.where(I, x, best_x)
                    best_u = torch.where(I, u, best_u)
                    best_costs = torch.where(improved, costs, best_costs)
                    best_du_norm = torch.where(
                        improved, full_du_norm, best_du_norm)
                    n_not_improved = torch.where(
                        improved, torch.zeros_like(n_not_improved),
                        n_not_improved + 1)

                    # An example that is back where it was one step earlier
                    # would alternate between this iterate and the last
                    # one until the iterations run out. If they would run
                    # out on the last one, account for it now, so that
                    # stopping here returns what going on would.
                    if back is not None and (self.lqr_iter - 1 - i) % 2:
                        again = back & (last_costs <= self._near(best_costs))
                        if bool(again.any()):
                            I = again.unsqueeze(0).unsqueeze(2)
                            best_x = torch.where(I, x_last, best_x)
                            best_u = torch.where(I, u_last, best_u)
                            best_costs = torch.where(
                                again, last_costs, best_costs)
                            best_du_norm = torch.where(
                                again, last_du_norm, best_du_norm)
                last_costs, last_du_norm = costs, full_du_norm

                if self.verbose > 0:
                    util.table_log('lqr', (
                        ('iter', i),
                        ('mean(cost)', torch.mean(best_costs).item(), '{:.4e}'),
                        ('||full_du||_max',
                         full_du_norm[active].max().item(), '{:.2e}'),
                        # TODO: alphas, total_qp_iters here is for the current
                        # iterate, not the best
                        ('mean(alphas)', mean_alphas.item(), '{:.2e}'),
                        ('total_qp_iters', int(n_total_qp_iter.item())),
                        ('n_active', n_active),
                    ))

                done = (full_du_norm < self.eps) | stuck | (
                    n_not_improved > self.not_improved_lim)
                active = active & ~done
                n_active = int(active.sum().item())
                if n_active == 0:
                    break
                if self.vectorize and n_active < n_batch:
                    rows = active.nonzero().squeeze(1)

        if best_x is None:
            raise ValueError('lqr_iter must be positive.')

        x, u = best_x, best_u
        full_du_norm = best_du_norm

        if self.backprop and torch.is_grad_enabled():
            # Make the fixed point differentiable with respect to
            # the cost, the dynamics and the initial state.
            # The expansions are only kept differentiable when the module
            # depends on something that requires grad. Otherwise autograd
            # would still track them through the points they are taken at,
            # and the solution would come back attached to a useless graph.
            if isinstance(dx, LinDx):
                F, f = dx.F, dx.f
            else:
                F, f = self.linearize_dynamics(
                    x, u, dx, diff=self._output_requires_grad(dx, x[0], u[0]))

            if isinstance(cost, QuadCost):
                C, c = cost.C, cost.c
            else:
                C, c, _ = self.approximate_cost(
                    x, u, cost, diff=self._output_requires_grad(
                        cost, torch.cat((x[0], u[0]), 1)))

            x, u = self.solve_lqr_subproblem(
                x_init, C, c, F, f, cost, dx, x, u, no_op_forward=True)

        if self.detach_unconverged:
            if full_du_norm.max().item() > self.eps:
                if self.exit_unconverged:
                    raise UnconvergedError(
                        'iLQR did not converge to a fixed point: '
                        'max ||du|| = {:.2e} > eps = {:.2e}. Increase '
                        'lqr_iter/eps or pass exit_unconverged=False.'.format(
                            full_du_norm.max().item(), self.eps))

                if self.verbose >= 0:
                    warnings.warn(
                        "LQR Warning: All examples did not converge to a "
                        "fixed point. Detaching and *not* backpropping "
                        "through the bad examples.", RuntimeWarning,
                        stacklevel=2)

                I = (full_du_norm < self.eps).unsqueeze(0).unsqueeze(2)
                x = torch.where(I, x, x.detach())
                u = torch.where(I, u, u.detach())

        return (x, u, best_costs)

    def _near(self, best_costs):
        """The costs that count as no worse than ``best_costs``: within
        ``best_cost_eps`` and the round-off of the costs. Without the
        latter, the iterates of a single-precision solve whose costs are
        large stop being recorded long before the solve has converged."""
        noise = NOISE_ULPS*torch.finfo(best_costs.dtype).eps
        return best_costs + self.best_cost_eps + noise*best_costs.abs()

    @staticmethod
    def _same_controls(u, v):
        """The examples whose controls are exactly the same: [n_batch]."""
        return (u == v).transpose(0, 1).reshape(u.size(1), -1).all(dim=1)

    @staticmethod
    def _output_requires_grad(module, *inputs):
        """Whether a module depends on tensors that require grad (such as
        its parameters), probed with inputs that do not."""
        with torch.enable_grad():
            return module(*[v.detach() for v in inputs]).requires_grad

    @staticmethod
    def _check_like(x_init, **tensors):
        for name, v in tensors.items():
            if v is None:
                continue
            if v.dtype != x_init.dtype or v.device != x_init.device:
                raise ValueError(
                    '{} is {} on {} but x_init is {} on {}; the problem '
                    'must use a single dtype and device.'.format(
                        name, v.dtype, v.device, x_init.dtype, x_init.device))

    def solve_lqr_subproblem(self, x_init, C, c, F, f, cost, dynamics, x, u,
                             no_op_forward=False, rows=None, n_full=None):
        """One LQR step around ``(x, u)``.

        ``rows`` (indices into a batch of ``n_full`` examples) says that the
        arguments only hold these examples, so that the per-example options
        of the solver (bounds, ``u_zero_I``, ``prev_ctrl``) are cut down to
        them as well.
        """
        def take(v):
            per_example = torch.is_tensor(v) and v.ndimension() == 3 and \
                v.size(1) == n_full
            return v[:, rows] if rows is not None and per_example else v

        u_lower = take(self._like(self.u_lower, x_init))
        u_upper = take(self._like(self.u_upper, x_init))
        u_zero_I = take(self._like(self.u_zero_I, x_init))

        if self.slew_rate_penalty is None or isinstance(cost, Module):
            _lqr = LQRStep(
                n_state=self.n_state,
                n_ctrl=self.n_ctrl,
                T=self.T,
                u_lower=u_lower,
                u_upper=u_upper,
                u_zero_I=u_zero_I,
                true_cost=cost,
                true_dynamics=dynamics,
                delta_u=self.delta_u,
                linesearch_decay=self.linesearch_decay,
                max_linesearch_iter=self.max_linesearch_iter,
                delta_space=True,
                current_x=x,
                current_u=u,
                back_eps=self.back_eps,
                no_op_forward=no_op_forward,
                vectorize=self.vectorize,
            )
            return _lqr(x_init, C, c, F, f)
        else:
            n_ctrl = self.n_ctrl
            nsc = self.n_state + n_ctrl
            _n_state = nsc
            _nsc = _n_state + n_ctrl
            n_batch = C.size(1)
            kw = dict(dtype=C.dtype, device=C.device)

            _C = torch.zeros(self.T, n_batch, _nsc, _nsc, **kw)
            half_gamI = self.slew_rate_penalty*torch.eye(n_ctrl, **kw)
            _C[:, :, :n_ctrl, :n_ctrl] = half_gamI
            _C[:, :, -n_ctrl:, :n_ctrl] = -half_gamI
            _C[:, :, :n_ctrl, -n_ctrl:] = -half_gamI
            _C[:, :, -n_ctrl:, -n_ctrl:] = half_gamI
            slew_C = _C.clone()
            _C = _C + torch.nn.functional.pad(C, (n_ctrl, 0, n_ctrl, 0))

            _c = torch.cat((
                torch.zeros(self.T, n_batch, n_ctrl, **kw), c), 2)

            _F0 = torch.cat((
                torch.zeros(n_ctrl, self.n_state+n_ctrl, **kw),
                torch.eye(n_ctrl, **kw),
            ), 1).unsqueeze(0).unsqueeze(0).repeat(
                self.T-1, n_batch, 1, 1
            )
            _F1 = torch.cat((
                torch.zeros(self.T-1, n_batch, self.n_state, n_ctrl, **kw),
                F), 3)
            _F = torch.cat((_F0, _F1), 2)

            if f is not None and f.nelement() > 0:
                _f = torch.cat((
                    torch.zeros(self.T-1, n_batch, n_ctrl, **kw), f), 2)
            else:
                _f = None

            u_data = util.detach_maybe(u)
            if self.prev_ctrl is not None:
                prev_u = self.prev_ctrl
                if prev_u.ndimension() == 1:
                    prev_u = prev_u.unsqueeze(0)
                if prev_u.ndimension() == 2:
                    prev_u = prev_u.unsqueeze(0)
                prev_u = take(prev_u.detach().to(**kw)).expand(
                    1, n_batch, n_ctrl)
            else:
                prev_u = torch.zeros(1, n_batch, n_ctrl, **kw)
            utm1s = torch.cat((prev_u, u_data[:-1])).clone()
            _x = torch.cat((utm1s, x), 2)

            _x_init = torch.cat((prev_u[0], x_init), 1)

            if not isinstance(dynamics, LinDx):
                _dynamics = CtrlPassthroughDynamics(dynamics)
            else:
                _dynamics = LinDx(_F, _f)

            if isinstance(cost, QuadCost):
                _true_cost = QuadCost(_C, _c)
            else:
                _true_cost = SlewRateCost(
                    cost, slew_C, self.n_state, n_ctrl
                )

            _lqr = LQRStep(
                n_state=_n_state,
                n_ctrl=n_ctrl,
                T=self.T,
                u_lower=u_lower,
                u_upper=u_upper,
                u_zero_I=u_zero_I,
                true_cost=_true_cost,
                true_dynamics=_dynamics,
                delta_u=self.delta_u,
                linesearch_decay=self.linesearch_decay,
                max_linesearch_iter=self.max_linesearch_iter,
                delta_space=True,
                current_x=_x,
                current_u=u,
                back_eps=self.back_eps,
                no_op_forward=no_op_forward,
                vectorize=self.vectorize,
            )
            x, *rest = _lqr(_x_init, _C, _c, _F, _f)
            x = x[:, :, n_ctrl:]
            return [x] + rest

    def approximate_cost(self, x, u, Cf, diff=True):
        if self.slew_rate_penalty is not None:
            raise NotImplementedError(
                'Using a non-quadratic cost with a slew rate penalty is not '
                'implemented: the line search would be incorrect. More '
                'details: https://github.com/locuslab/mpc.pytorch/issues/12')

        if self.vectorize:
            return self._approximate_cost_batched(x, u, Cf, diff)

        with torch.enable_grad():
            tau = torch.cat((x, u), dim=2).detach().requires_grad_()
            costs = list()
            hessians = list()
            grads = list()
            for t in range(self.T):
                tau_t = tau[t]
                cost = Cf(tau_t)

                grad = torch.autograd.grad(cost.sum(), tau_t,
                                           create_graph=True, retain_graph=True)[0]
                hessian = list()
                for v_i in range(tau.shape[2]):
                    # ``create_graph`` keeps the Hessian differentiable with
                    # respect to the parameters of the cost.
                    hessian.append(
                        torch.autograd.grad(grad[:, v_i].sum(), tau_t,
                                            retain_graph=True,
                                            create_graph=diff)[0]
                    )
                hessian = torch.stack(hessian, dim=-1)
                costs.append(cost)
                grads.append(grad - util.bmv(hessian, tau_t))
                hessians.append(hessian)
            costs = torch.stack(costs, dim=0)
            grads = torch.stack(grads, dim=0)
            hessians = torch.stack(hessians, dim=0)
            if not diff:
                return hessians.detach(), grads.detach(), costs.detach()
            return hessians, grads, costs

    def _approximate_cost_batched(self, x, u, Cf, diff):
        """Second-order expansion of the cost for every time step from one
        call of the cost module."""
        T, n_batch = x.size(0), x.size(1)
        with torch.enable_grad():
            tau = torch.cat((x, u), dim=2).detach().reshape(T*n_batch, -1) \
                .requires_grad_()
            n_tau = tau.size(1)
            costs = Cf(tau)
            grad = torch.autograd.grad(costs.sum(), tau, create_graph=True)[0]
            hessian = []
            for i in range(n_tau):
                # ``create_graph`` keeps the Hessian differentiable with
                # respect to the parameters of the cost.
                hessian.append(torch.autograd.grad(
                    grad[:, i].sum(), tau, retain_graph=True,
                    create_graph=diff)[0])
            hessian = torch.stack(hessian, dim=-1)
            grads = grad - util.bmv(hessian, tau)

            hessians = hessian.view(T, n_batch, n_tau, n_tau)
            grads = grads.view(T, n_batch, n_tau)
            costs = costs.view(T, n_batch)
        if not diff:
            return hessians.detach(), grads.detach(), costs.detach()
        return hessians, grads, costs

    def linearize_dynamics(self, x, u, dynamics, diff):
        """First-order expansion x_{t+1} ~= F_t [x_t; u_t] + f_t of the
        dynamics along the trajectory ``(x, u)``.

        With ``diff=True`` the result stays differentiable with respect to
        the parameters of ``dynamics``.
        """
        n_batch = x[0].size(0)
        T, n_state, n_ctrl = self.T, self.n_state, self.n_ctrl
        x, u = x.detach(), u.detach()

        if T == 1:
            # A single time step has no transition to linearize.
            return (x.new_zeros(0, n_batch, n_state, n_state+n_ctrl),
                    x.new_zeros(0, n_batch, n_state))

        if self.grad_method == GradMethods.ANALYTIC:
            with torch.set_grad_enabled(diff and torch.is_grad_enabled()):
                _u = u[:-1].reshape(-1, n_ctrl)
                _x = x[:-1].reshape(-1, n_state)

                # This inefficiently calls dynamics again, but is worth it
                # because we can efficiently compute grad_input for every
                # time step at once.
                _new_x = dynamics(_x, _u)
                R, S = dynamics.grad_input(_x, _u)

                f = _new_x - util.bmv(R, _x) - util.bmv(S, _u)
                f = f.view(T-1, n_batch, n_state)

                R = R.contiguous().view(T-1, n_batch, n_state, n_state)
                S = S.contiguous().view(T-1, n_batch, n_state, n_ctrl)
                F = torch.cat((R, S), 3)
            return F, f

        elif self.grad_method == GradMethods.AUTO_DIFF:
            if self.vectorize:
                return self._linearize_autodiff_batched(x, u, dynamics, diff)

            F, f = [], []
            with torch.enable_grad():
                for t in range(T-1):
                    xt = x[t].clone().requires_grad_()
                    ut = u[t].clone().requires_grad_()
                    new_x = dynamics(xt, ut)

                    # ``create_graph`` keeps the Jacobian differentiable
                    # with respect to the parameters of the dynamics.
                    Rt, St = [], []
                    for j in range(n_state):
                        Rj, Sj = torch.autograd.grad(
                            new_x[:, j].sum(), [xt, ut],
                            retain_graph=True, create_graph=diff,
                            allow_unused=True)
                        Rt.append(torch.zeros_like(xt) if Rj is None else Rj)
                        St.append(torch.zeros_like(ut) if Sj is None else Sj)
                    Rt = torch.stack(Rt, dim=1)
                    St = torch.stack(St, dim=1)

                    ft = new_x - util.bmv(Rt, xt) - util.bmv(St, ut)
                    F.append(torch.cat((Rt, St), 2))
                    f.append(ft)
                F = torch.stack(F, 0)
                f = torch.stack(f, 0)
            if not diff:
                F, f = F.detach(), f.detach()
            return F, f

        elif self.grad_method == GradMethods.FINITE_DIFF:
            # Central differences on every coordinate of (x, u).
            eps = self.fd_eps
            if eps is None:
                eps = 1e-4 if x.dtype == torch.float64 else 3e-3
            n_tau = n_state + n_ctrl
            eye = eps*torch.eye(n_tau, dtype=x.dtype, device=x.device)
            with torch.set_grad_enabled(diff and torch.is_grad_enabled()):
                if self.vectorize:
                    # All time steps, batch elements and perturbations
                    # in one call.
                    xu = torch.cat((x[:-1], u[:-1]), 2).reshape(-1, n_tau)
                    pert = torch.cat((xu.unsqueeze(0) + eye.unsqueeze(1),
                                      xu.unsqueeze(0) - eye.unsqueeze(1)))
                    pert = pert.reshape(-1, n_tau)
                    out = dynamics(pert[:, :n_state], pert[:, n_state:])
                    out = out.view(2, n_tau, -1, n_state)
                    F = ((out[0] - out[1])/(2.*eps)).permute(1, 2, 0)
                    new_x = dynamics(xu[:, :n_state], xu[:, n_state:])
                    f = new_x - util.bmv(F, xu)
                    F = F.reshape(T-1, n_batch, n_state, n_tau)
                    f = f.view(T-1, n_batch, n_state)
                    return F, f

                F, f = [], []
                for t in range(T-1):
                    xt, ut = x[t], u[t]
                    new_x = dynamics(xt, ut)
                    cols = []
                    for i in range(n_state):
                        d = eye[i, :n_state]
                        cols.append((dynamics(xt + d, ut) -
                                     dynamics(xt - d, ut))/(2.*eps))
                    for i in range(n_ctrl):
                        d = eye[n_state+i, n_state:]
                        cols.append((dynamics(xt, ut + d) -
                                     dynamics(xt, ut - d))/(2.*eps))
                    Ft = torch.stack(cols, dim=2)
                    ft = new_x - util.bmv(Ft, torch.cat((xt, ut), 1))
                    F.append(Ft)
                    f.append(ft)
                F = torch.stack(F, 0)
                f = torch.stack(f, 0)
            return F, f

        elif self.grad_method == GradMethods.ANALYTIC_CHECK:
            raise NotImplementedError(
                'GradMethods.ANALYTIC_CHECK is not implemented.')
        else:
            raise ValueError('Unknown grad_method: {}'.format(self.grad_method))

    def _linearize_autodiff_batched(self, x, u, dynamics, diff):
        """AUTO_DIFF Jacobians for every time step from one forward and one
        backward pass: the points are tiled ``n_state`` times and tile ``j``
        is back-propagated from output coordinate ``j``."""
        T, n_state, n_ctrl = self.T, self.n_state, self.n_ctrl
        n_batch = x.size(1)
        n_rows = (T-1)*n_batch
        with torch.enable_grad():
            _x = x[:-1].reshape(n_rows, n_state)
            _u = u[:-1].reshape(n_rows, n_ctrl)
            xr = _x.repeat(n_state, 1).requires_grad_()
            ur = _u.repeat(n_state, 1).requires_grad_()
            out = dynamics(xr, ur)
            seed = torch.eye(n_state, dtype=out.dtype, device=out.device) \
                .repeat_interleave(n_rows, dim=0)
            # ``create_graph`` keeps the Jacobian differentiable with
            # respect to the parameters of the dynamics.
            R, S = torch.autograd.grad(
                out, [xr, ur], grad_outputs=seed,
                retain_graph=diff, create_graph=diff, allow_unused=True)
            R = torch.zeros_like(xr) if R is None else R
            S = torch.zeros_like(ur) if S is None else S
            R = R.view(n_state, n_rows, n_state).transpose(0, 1)
            S = S.view(n_state, n_rows, n_ctrl).transpose(0, 1)

            f = out[:n_rows] - util.bmv(R, _x) - util.bmv(S, _u)
            F = torch.cat((R, S), 2).reshape(
                T-1, n_batch, n_state, n_state+n_ctrl)
            f = f.view(T-1, n_batch, n_state)
        if not diff:
            F, f = F.detach(), f.detach()
        return F, f
