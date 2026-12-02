"""Swing up the Gymnasium pendulum with MPC on its known dynamics.

    python examples/gym_pendulum.py --steps 200 --render
    python examples/gym_pendulum.py --device cuda
"""
import argparse
import logging
import math
import time

import gymnasium as gym
import numpy as np
import torch

from mpc import mpc

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

ENV_NAME = "Pendulum-v1"
TIMESTEPS = 10  # T
N_BATCH = 1
LQR_ITER = 5
ACTION_LOW = -2.0
ACTION_HIGH = 2.0


def angle_normalize(x):
    return (((x + math.pi) % (2 * math.pi)) - math.pi)


class PendulumDynamics(torch.nn.Module):
    """The dynamics of Pendulum-v1 on the state (theta, theta_dot)."""

    def forward(self, state, action):
        th = state[:, 0].view(-1, 1)
        thdot = state[:, 1].view(-1, 1)

        g = 10
        m = 1
        l = 1
        dt = 0.05

        u = action
        u = torch.clamp(u, -2, 2)

        newthdot = thdot + (3 * g / (2 * l) * torch.sin(th) + 3. / (m * l ** 2) * u) * dt
        newthdot = torch.clamp(newthdot, -8, 8)
        newth = th + newthdot * dt

        state = torch.cat((angle_normalize(newth), newthdot), dim=1)
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--render', action='store_true',
                        help='show the pendulum (needs pygame)')
    parser.add_argument('--device', default='cpu', help='cpu or cuda')
    args = parser.parse_args()
    device = torch.device(args.device)

    downward_start = True
    # .unwrapped bypasses the default TimeLimit wrapper and exposes .state
    env = gym.make(
        ENV_NAME, render_mode='human' if args.render else None).unwrapped
    env.reset(seed=0)
    if downward_start:
        env.state = np.array([np.pi, 1.])

    nx = 2
    nu = 1

    u_init = None

    # swingup goal (observe theta and theta_dt)
    goal_weights = torch.tensor((1., 0.1), device=device)  # nx
    goal_state = torch.tensor((0., 0.), device=device)  # nx
    ctrl_penalty = 0.001
    q = torch.cat((
        goal_weights,
        ctrl_penalty * torch.ones(nu, device=device)
    ))  # nx + nu
    px = -torch.sqrt(goal_weights) * goal_state
    p = torch.cat((px, torch.zeros(nu, device=device)))
    Q = torch.diag(q).repeat(TIMESTEPS, N_BATCH, 1, 1)  # T x B x nx+nu x nx+nu
    p = p.repeat(TIMESTEPS, N_BATCH, 1)
    cost = mpc.QuadCost(Q, p)  # T x B x nx+nu (linear component of cost)
    dynamics = PendulumDynamics()

    # run MPC
    total_reward = 0
    for i in range(args.steps):
        state = torch.tensor(
            env.state, dtype=torch.float32, device=device).view(1, -1)
        command_start = time.perf_counter()
        # recreate controller using updated u_init (kind of wasteful right?)
        ctrl = mpc.MPC(nx, nu, TIMESTEPS, u_lower=ACTION_LOW, u_upper=ACTION_HIGH, lqr_iter=LQR_ITER,
                       exit_unconverged=False, eps=1e-2,
                       n_batch=N_BATCH, backprop=False, verbose=0, u_init=u_init,
                       grad_method=mpc.GradMethods.AUTO_DIFF)

        # compute action based on current state, dynamics, and cost
        nominal_states, nominal_actions, nominal_objs = ctrl(state, cost, dynamics)
        action = nominal_actions[0]  # take first planned action
        u_init = torch.cat((nominal_actions[1:], torch.zeros(1, N_BATCH, nu, device=device)), dim=0)

        elapsed = time.perf_counter() - command_start
        s, r, _, _, _ = env.step(action.view(-1).cpu().numpy())
        total_reward += r
        logger.debug("action taken: %.4f cost received: %.4f time taken: %.5fs", action.item(), -r, elapsed)

    env.close()
    logger.info("Total reward %f", total_reward)
