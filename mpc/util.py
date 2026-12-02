import numbers
import operator

import torch


def is_number(v):
    """True for plain Python/NumPy real scalars (used for scalar control bounds)."""
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def jacobian(f, x, eps):
    """Central finite-difference Jacobian of ``f`` at a single (unbatched) point."""
    if x.ndimension() == 2:
        assert x.size(0) == 1
        x = x.squeeze()

    e = torch.eye(len(x), dtype=x.dtype, device=x.device)
    J = []
    for i in range(len(x)):
        J.append((f(x + eps*e[i]) - f(x - eps*e[i]))/(2.*eps))
    J = torch.stack(J).transpose(0, 1)
    return J


def expandParam(X, n_batch, nDim):
    if X.ndimension() in (0, nDim):
        return X, False
    elif X.ndimension() == nDim - 1:
        return X.unsqueeze(0).expand(*([n_batch] + list(X.size()))), True
    else:
        raise RuntimeError("Unexpected number of dimensions.")


def bdiag(d):
    assert d.ndimension() == 2
    return torch.diag_embed(d)


# Batched products of the small matrices the solver works with.
#
# On the CPU these are BLAS calls. On the GPU, cuBLAS' batched products are
# slow for many tiny matrices, so there they are written as a broadcast
# multiply followed by a sum, which is several times faster. Products whose
# temporary would exceed this many elements per batch entry use matmul.
CUDA_BROADCAST_MAX = 1024


def mm(A, B):
    """Batched matrix product ``A @ B`` with broadcasting batch dimensions."""
    if A.is_cuda and A.size(-2)*A.size(-1)*B.size(-1) <= CUDA_BROADCAST_MAX:
        return (A.unsqueeze(-1)*B.unsqueeze(-3)).sum(-2)
    return torch.matmul(A, B)


def mv(A, x):
    """Batched matrix-vector product with broadcasting batch dimensions."""
    if A.is_cuda and A.size(-2)*A.size(-1) <= CUDA_BROADCAST_MAX:
        return (A*x.unsqueeze(-2)).sum(-1)
    return torch.matmul(A, x.unsqueeze(-1)).squeeze(-1)


def dot(x, y):
    """Batched inner product over the last dimension."""
    if x.is_cuda:
        return (x*y).sum(-1)
    return torch.matmul(x.unsqueeze(-2), y.unsqueeze(-1)).squeeze(-1).squeeze(-1)


def quad(x, Q):
    """Batched quadratic form ``x^T Q x`` over the last dimension(s)."""
    if x.is_cuda and Q.size(-2)*Q.size(-1) <= CUDA_BROADCAST_MAX:
        return ((x.unsqueeze(-1)*Q).sum(-2)*x).sum(-1)
    return torch.matmul(torch.matmul(x.unsqueeze(-2), Q),
                        x.unsqueeze(-1)).squeeze(-1).squeeze(-1)


def bger(x, y):
    return x.unsqueeze(2) * y.unsqueeze(1)


def bmv(X, y):
    return mv(X, y)


def bquad(x, Q):
    return quad(x, Q)


def bdot(x, y):
    return dot(x, y)


def clamp(x, lower, upper):
    """Out-of-place element-wise clamp; bounds may be scalars or tensors."""
    if torch.is_tensor(lower):
        x = torch.maximum(x, lower)
    elif lower is not None:
        x = x.clamp(min=lower)
    if torch.is_tensor(upper):
        x = torch.minimum(x, upper)
    elif upper is not None:
        x = x.clamp(max=upper)
    return x


def saturate(x, lower, upper):
    """``clamp`` whose derivative is one on the bounds as well as between
    them (and zero outside).

    The derivative PyTorch gives ``clamp`` at ``x == bound`` depends on the
    version (one up to 2.x, zero or a half later on). A dynamics model that
    saturates its controls needs it to be one: the solver puts controls
    exactly on their bounds, and with a zero derivative there they would
    look as if they had no effect on the state.
    """
    inside = ((x >= lower) & (x <= upper)).to(x.dtype)
    return clamp(x, lower, upper).detach() + inside*(x - x.detach())


def eclamp(x, lower, upper):
    # In-place!!
    if torch.is_tensor(lower):
        assert x.size() == lower.size()

    if torch.is_tensor(upper):
        assert x.size() == upper.size()

    return x.copy_(clamp(x, lower, upper))


def lu_factor(A):
    """Batched LU factorization ``(LU, pivots)``.

    Like ``torch.linalg.lu_factor`` it raises on an exactly singular matrix.
    """
    LU, pivots, info = torch.linalg.lu_factor_ex(A)
    if bool((info != 0).any()):
        raise RuntimeError(
            'LU factorization failed: the matrix is singular. For the MPC '
            'solver this means the control part of the cost Hessian is not '
            'positive definite.')
    return LU, pivots


def get_data_maybe(x):
    return x.detach() if torch.is_tensor(x) else x


_seen_tables = []
def table_log(tag, d):
    # TODO: There's probably a better way to handle formatting here,
    # or a better way altogether to replace this quick hack.
    global _seen_tables

    def print_row(r):
        print('| ' + ' | '.join(r) + ' |')

    if tag not in _seen_tables:
        print_row(map(operator.itemgetter(0), d))
        _seen_tables.append(tag)

    s = []
    for di in d:
        assert len(di) in [2,3]
        if len(di) == 3:
            e, fmt = di[1:]
            s.append(fmt.format(e))
        else:
            e = di[1]
            s.append(str(e))
    print_row(s)


def get_traj(T, u, x_init, dynamics):
    """Roll the (detached) dynamics out from ``x_init`` under the controls ``u``."""
    from .mpc import LinDx

    if isinstance(dynamics, LinDx):
        F = get_data_maybe(dynamics.F)
        f = get_data_maybe(dynamics.f)
        if f is not None and f.nelement() == 0:
            f = None
        if f is not None:
            assert f.shape == F.shape[:3]

    x = [get_data_maybe(x_init)]
    with torch.no_grad():
        for t in range(T-1):
            xt = x[t]
            ut = get_data_maybe(u[t])
            if isinstance(dynamics, LinDx):
                xut = torch.cat((xt, ut), 1)
                new_x = bmv(F[t], xut)
                if f is not None:
                    new_x = new_x + f[t]
            else:
                new_x = dynamics(xt, ut)
            x.append(new_x)
    x = torch.stack(x, dim=0)
    return x


def get_cost(T, u, cost, dynamics=None, x_init=None, x=None,
             batch_time=False):
    assert x_init is not None or x is not None

    if x is None:
        x = get_traj(T, u, x_init, dynamics)

    xu = torch.cat((x, u), 2)
    return traj_cost(T, xu, cost, batch_time).sum(dim=0)


def traj_cost(T, xu, cost, batch_time=False):
    """Per-step costs of the trajectories ``xu``: [T, ..., n_state+n_ctrl].

    Extra dimensions between the time and the feature dimension (e.g. the
    candidates of a line search) broadcast against the batch dimension of a
    QuadCost. A module cost is called with [n_rows, n_tau], once per time
    step or, with ``batch_time``, once for all of them.
    """
    from .mpc import QuadCost

    if isinstance(cost, QuadCost):
        C = get_data_maybe(cost.C)[:T]
        c = get_data_maybe(cost.c)[:T]
        while C.dim() < xu.dim() + 1:
            C, c = C.unsqueeze(1), c.unsqueeze(1)
        return 0.5*quad(xu, C) + dot(xu, c)

    lead = xu.shape[1:-1]
    if batch_time:
        return cost(xu.reshape(-1, xu.size(-1))).view(T, *lead)
    flat = xu.reshape(T, -1, xu.size(-1))
    return torch.stack([cost(flat[t]) for t in range(T)]).view(T, *lead)


def detach_maybe(x):
    if x is None:
        return None
    return x if not x.requires_grad else x.detach()


def data_maybe(x):
    if x is None:
        return None
    return x.detach()
