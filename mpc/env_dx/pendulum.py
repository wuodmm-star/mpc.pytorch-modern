import math
import os

import torch
from torch import nn

from mpc import util
from mpc.env_dx._video import frames_to_video


def _new_axes(ax):
    # Imported lazily so that using the dynamics needs neither matplotlib
    # nor a particular backend.
    import matplotlib.pyplot as plt
    if ax is None:
        with plt.style.context('bmh'):
            fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.get_figure()
    return fig, ax

class PendulumDx(nn.Module):
    def __init__(self, params=None, simple=True):
        super().__init__()
        self.simple = simple

        self.max_torque = 2.0
        self.dt = 0.05
        self.n_state = 3
        self.n_ctrl = 1

        if params is None:
            if simple:
                # gravity (g), mass (m), length (l)
                self.params = torch.tensor((10., 1., 1.))
            else:
                # gravity (g), mass (m), length (l), damping (d), gravity bias (b)
                self.params = torch.tensor((10., 1., 1., 0., 0.))
        else:
            self.params = params

        assert len(self.params) == (3 if simple else 5)

        self.goal_state = torch.tensor([1., 0., 0.])
        self.goal_weights = torch.tensor([1., 1., 0.1])
        self.ctrl_penalty = 0.001
        self.lower, self.upper = -2., 2.

        self.mpc_eps = 1e-3
        self.linesearch_decay = 0.2
        self.max_linesearch_iter = 5

    def forward(self, x, u):
        squeeze = x.ndimension() == 1

        if squeeze:
            x = x.unsqueeze(0)
            u = u.unsqueeze(0)

        assert x.ndimension() == 2
        assert x.shape[0] == u.shape[0]
        assert x.shape[1] == 3
        assert u.shape[1] == 1
        assert u.ndimension() == 2

        # Follow the device of the states (keeps ``self.params`` a leaf).
        params = self.params.to(x.device)

        if not hasattr(self, 'simple') or self.simple:
            g, m, l = torch.unbind(params)
        else:
            g, m, l, d, b = torch.unbind(params)

        u = util.saturate(u, -self.max_torque, self.max_torque)[:,0]
        cos_th, sin_th, dth = torch.unbind(x, dim=1)
        th = torch.atan2(sin_th, cos_th)
        if not hasattr(self, 'simple') or self.simple:
            newdth = dth + self.dt*(-3.*g/(2.*l) * (-sin_th) + 3. * u / (m*l**2))
        else:
            sin_th_bias = torch.sin(th + b)
            newdth = dth + self.dt*(
                -3.*g/(2.*l) * (-sin_th_bias) + 3. * u / (m*l**2) - d*th)
        newth = th + newdth*self.dt
        state = torch.stack((torch.cos(newth), torch.sin(newth), newdth), dim=1)

        if squeeze:
            state = state.squeeze(0)
        return state

    def get_frame(self, x, ax=None):
        x = util.get_data_maybe(x.view(-1)).cpu()
        assert len(x) == 3
        l = self.params[2].item()

        cos_th, sin_th, dth = x.tolist()
        x = sin_th*l
        y = cos_th*l

        fig, ax = _new_axes(ax)

        ax.plot((0,x), (0, y), color='k')
        ax.set_xlim((-l*1.2, l*1.2))
        ax.set_ylim((-l*1.2, l*1.2))
        return fig, ax

    def get_true_obj(self):
        q = torch.cat((
            self.goal_weights,
            self.ctrl_penalty*torch.ones(self.n_ctrl)
        ))
        assert not hasattr(self, 'mpc_lin')
        px = -torch.sqrt(self.goal_weights)*self.goal_state #+ self.mpc_lin
        p = torch.cat((px, torch.zeros(self.n_ctrl)))
        return q, p


if __name__ == '__main__':
    import tempfile
    import matplotlib.pyplot as plt

    dx = PendulumDx()
    n_batch, T = 8, 50
    u = torch.zeros(T, n_batch, dx.n_ctrl)
    xinit = torch.zeros(n_batch, dx.n_state)
    xinit[:,0] = math.cos(0)
    xinit[:,1] = math.sin(0)
    x = xinit
    with tempfile.TemporaryDirectory() as t_dir:
        for t in range(T):
            x = dx(x, u[t])
            fig, ax = dx.get_frame(x[0])
            fig.savefig(os.path.join(t_dir, '{:03d}.png'.format(t)))
            plt.close(fig)
        print('Saved', frames_to_video(t_dir, 'pendulum_vid.mp4'))
