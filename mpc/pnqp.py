import warnings

import torch

from . import util

# Sufficient-decrease constant, step-size decay and maximum number of
# backtracking steps of the line search, and the tolerance on the norm of the
# Newton step below which an example counts as solved.
GAMMA = 0.1
DECAY = 0.5
MAX_LINESEARCH = 20
TOL = 1e-4


def pnqp(H, q, lower, upper, x_init=None, n_iter=20):
    """Batched projected-Newton solver for the box-constrained QPs

        min_x 0.5 x^T H x + q^T x   s.t.  lower <= x <= upper

    Returns ``(x, H_free_factor, If, n_iter)`` where ``If`` is the 0/1 mask of
    the free (unclamped) coordinates and ``H_free_factor`` is the LU
    factorization ``(LU, pivots)`` of the free block (or the free block
    itself when ``n == 1``).

    Every example is solved independently of the others in the batch: each
    has its own step size and stops when it is solved, and an example whose
    full Newton step is not acceptable falls back to a Newton step on a
    reduced free set (see ``_refine``) with a backtracking line search. The
    result of an example does not depend on what else is in the batch.
    """
    n_batch, n, _ = H.size()
    pnqp_I = 1e-11*torch.eye(n, dtype=H.dtype, device=H.device).expand_as(H)

    def newton(Ic, g):
        """Newton step on the coordinates that are not in ``Ic``."""
        free = ~Ic
        g_ = g.masked_fill(Ic, 0.)
        H_ = H.masked_fill(~(free.unsqueeze(2) & free.unsqueeze(1)), 0.) + \
            pnqp_I
        if n == 1:
            return -(1./H_.squeeze(2))*g_, H_, None
        LU, pivots, info = torch.linalg.lu_factor_ex(H_)
        dx = -torch.linalg.lu_solve(LU, pivots, g_.unsqueeze(2)).squeeze(2)
        return dx, (LU, pivots), info

    def armijo_ok(x, g, new_x):
        # Decrease of the objective over the decrease predicted by the
        # gradient. The objective is quadratic, so its change along
        # ``d = new_x - x`` is exactly ``g.d + 0.5 d^T H d``: no difference
        # of two objective values, which would cancel in single precision.
        # NaNs (0/0 when the step is clamped away) count as failures.
        d = new_x - x
        return util.bdot(d, g + 0.5*util.bmv(H, d))/util.bdot(d, g) > GAMMA

    if x_init is None:
        if n == 1:
            x_init = -(1./H.squeeze(2))*q
        else:
            H_lu = util.lu_factor(H)
            x_init = -torch.linalg.lu_solve(*H_lu, q.unsqueeze(2)).squeeze(2)

    x = util.clamp(x_init, lower, upper)
    # A coordinate within round-off of a bound counts as being on it. With
    # an exact comparison, a coordinate that is 1e-17 away from the bound
    # it is pushed against is free: its Newton step leaves the box, no
    # multiple of the clamped step is acceptable, and the example is left
    # where it is with a free set that is wrong.
    edge = torch.finfo(H.dtype).eps**0.75
    lower_edge = lower + edge*(1. + abs(lower))
    upper_edge = upper - edge*(1. + abs(upper))
    # Examples that are finished: solved, or left without an acceptable step.
    done = torch.zeros(n_batch, dtype=torch.bool, device=x.device)
    last = None

    for i in range(n_iter):
        g = util.bmv(H, x) + q

        at_lower, at_upper = x <= lower_edge, x >= upper_edge
        Ic = (at_lower & (g > 0)) | (at_upper & (g < 0))
        If = (~Ic).to(x.dtype)
        dx, H_factor, info = newton(Ic, g)
        if last is not None:
            # A finished example returns what it had when it finished.
            If, H_factor = _keep(done, last, (If, H_factor))

        # An example whose Newton step is tiny and stays in the box is
        # solved: the step lands on the exact minimizer over the free
        # coordinates. A tiny step that leaves the box is not the end: a
        # coordinate that was (almost) on its bound has to be clamped
        # first, which the next iteration takes into account.
        new_x = x + dx
        solved = (torch.norm(dx, 2, 1) < TOL) & ~done & (
            (new_x >= lower) & (new_x <= upper)).all(dim=1)
        # Examples that still have work to do.
        J = ~solved & ~done
        if n == 1:
            status = int(J.any())
        else:
            # One host/device round trip for both checks.
            status = int(J.any().int() + 2*(info != 0).any().int())
        if status >= 2:
            raise RuntimeError(
                'pnqp: singular Hessian block; the control part of the cost '
                'Hessian must be positive definite.')

        x = torch.where(solved.unsqueeze(1), new_x, x)
        if status == 0:
            return x, H_factor, If, i
        done = done | solved
        last = (If, H_factor)

        # The others try the full Newton step first.
        new_x = util.clamp(new_x, lower, upper)
        fail = J & ~armijo_ok(x, g, new_x)

        if bool(fail.any()):
            # Backtrack, per example, along a direction that is feasible.
            dx = _refine(newton, Ic, g, dx, at_lower, at_upper, fail)
            alpha = torch.ones(n_batch, dtype=x.dtype, device=x.device)
            for _ in range(MAX_LINESEARCH):
                cand = util.clamp(x + alpha.unsqueeze(1)*dx, lower, upper)
                ok = fail & armijo_ok(x, g, cand)
                new_x = torch.where(ok.unsqueeze(1), cand, new_x)
                fail = fail & ~ok
                if not bool(fail.any()):
                    break
                alpha = torch.where(fail, alpha*DECAY, alpha)

            # No acceptable step: the example stays where it is, and would
            # do so in every later iteration.
            J = J & ~fail
            done = done | fail

        x = torch.where(J.unsqueeze(1), new_x, x)

    if bool(J.any()):
        warnings.warn("pnqp: did not converge in {} iterations".format(n_iter),
                      RuntimeWarning, stacklevel=2)
    return x, H_factor, If, i


def _keep(rows, old, new):
    """``old`` for the examples in ``rows`` and ``new`` for the others."""
    if torch.is_tensor(new):
        return torch.where(rows.view(-1, *[1]*(new.dim() - 1)), old, new)
    return tuple(_keep(rows, o, n) for o, n in zip(old, new))


def _refine(newton, Ic, g, dx, at_lower, at_upper, rows):
    """Newton direction on a reduced free set, for the examples in ``rows``.

    A coordinate that sits on a bound with the gradient pointing into the
    box is free, but the Newton step can still push it out of the box. The
    clamped step is then no longer a descent direction and backtracking on
    it can stall. Such coordinates are clamped as well and the step is
    recomputed until none is left, which gives a feasible descent direction.
    """
    rows = rows.unsqueeze(1)
    for _ in range(Ic.size(1)):
        blocked = ~Ic & rows & (
            (at_lower & (dx < 0)) | (at_upper & (dx > 0)))
        if not bool(blocked.any()):
            break
        Ic = Ic | blocked
        dx = torch.where(rows, newton(Ic, g)[0], dx)
    return dx
