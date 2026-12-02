#!/usr/bin/env python3

import argparse
import math
import os
import tempfile

import torch

from mpc import mpc
from mpc.mpc import GradMethods
from mpc.env_dx import pendulum, cartpole
from mpc.env_dx._video import frames_to_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='pendulum')
    parser.add_argument('--device', type=str, default='cpu',
                        help='cpu or cuda')
    parser.add_argument('--ep_length', type=int, default=100)
    args = parser.parse_args()

    n_batch = 1
    if args.env == 'pendulum':
        T = 20
        dx = pendulum.PendulumDx()
        xinit = torch.zeros(n_batch, dx.n_state)
        th = 1.0
        xinit[:,0] = math.cos(th)
        xinit[:,1] = math.sin(th)
        xinit[:,2] = -0.5
    elif args.env == 'cartpole':
        T = 20
        dx = cartpole.CartpoleDx()
        xinit = torch.zeros(n_batch, dx.n_state)
        th = 0.5
        xinit[:,2] = math.cos(th)
        xinit[:,3] = math.sin(th)
    else:
        assert False

    import matplotlib.pyplot as plt

    q, p = dx.get_true_obj()
    xinit, q, p = xinit.to(args.device), q.to(args.device), p.to(args.device)

    u = None
    with tempfile.TemporaryDirectory() as t_dir:
        for t in range(args.ep_length):
            x, u = solve_lqr(
                dx, xinit, q, p, T, dx.linesearch_decay,
                dx.max_linesearch_iter, u)

            fig, ax = dx.get_frame(x[0])
            fig.savefig(os.path.join(t_dir, '{:03d}.png'.format(t)))
            plt.close(fig)

            u = torch.cat((u[1:-1], u[-2:]), 0).contiguous()
            xinit = x[1]

        print('Saved', frames_to_video(t_dir, 'ctrl_{}.mp4'.format(args.env)))


def solve_lqr(dx, xinit, q, p, T,
              linesearch_decay, max_linesearch_iter, u_init=None):
    n_sc = dx.n_state+dx.n_ctrl

    n_batch = 1
    Q = torch.diag(q).unsqueeze(0).unsqueeze(0).repeat(
        T, n_batch, 1, 1
    )
    p = p.unsqueeze(0).repeat(T, n_batch, 1)

    cost = mpc.QuadCost(Q, p)

    lqr_iter = 100 if u_init is None else 10
    x_lqr, u_lqr, objs_lqr = mpc.MPC(
        dx.n_state, dx.n_ctrl, T,
        u_lower=dx.lower, u_upper=dx.upper, u_init=u_init,
        lqr_iter=lqr_iter,
        verbose=1,
        exit_unconverged=False,
        detach_unconverged=False,
        linesearch_decay=linesearch_decay,
        max_linesearch_iter=max_linesearch_iter,
        grad_method=GradMethods.AUTO_DIFF,
        eps=1e-4,
        # slew_rate_penalty=self.slew_rate_penalty,
        # prev_ctrl=prev_ctrl,
    )(xinit, cost, dx)
    return x_lqr, u_lqr


if __name__ == '__main__':
    main()
