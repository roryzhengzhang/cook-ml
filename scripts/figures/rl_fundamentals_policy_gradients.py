"""Chapter 8 figures and numbers: gradient variance and REINFORCE variants on CartPole."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *


def reinforce(variant, seed, total=150_000, gamma=.99, batch_steps=2000, lr=.01):
    env = gym.make('CartPole-v1'); torch.manual_seed(seed)
    pi = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
    vf = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
    opt, vopt = torch.optim.Adam(pi.parameters(), lr), torch.optim.Adam(vf.parameters(), lr)
    steps, xs, ys = 0, [], []
    obs, _ = env.reset(seed=seed)
    while steps < total:
        O, A, W, lens, n = [], [], [], [], 0
        while n < batch_steps:
            rews, done = [], False
            while not done:
                with torch.no_grad():
                    p = torch.softmax(pi(torch.as_tensor(obs)), -1)
                a = int(torch.rand(()) > p[0]); O.append(obs); A.append(a)
                obs, r, term, trunc, _ = env.step(a); rews.append(r); done = term or trunc
            obs, _ = env.reset()
            G, g = np.zeros(len(rews)), 0.
            for t in reversed(range(len(rews))):
                g = rews[t] + gamma * g; G[t] = g
            W.append(np.full(len(rews), G[0]) if variant == 'total' else G); lens.append(len(rews)); n += len(rews)
        steps += n; xs.append(steps); ys.append(np.mean(lens))
        o, a, w = torch.as_tensor(np.array(O)), torch.as_tensor(A), torch.as_tensor(np.concatenate(W), dtype=torch.float32)
        adv = w
        if variant == 'baseline':
            adv = w - vf(o)[:, 0].detach()
            for _ in range(40):
                l = ((vf(o)[:, 0] - w) ** 2).mean(); vopt.zero_grad(); l.backward(); vopt.step()
        adv = adv / (w.std() + 1e-8) if variant == 'baseline' else adv / w.abs().mean()
        logp = torch.log_softmax(pi(o), -1)[torch.arange(len(a)), a]
        loss = -(logp * adv).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return xs, ys


def cartpole():
    names = ['total', 'togo', 'baseline']
    out = run_jobs([(reinforce, (v, s)) for v in names for s in range(6)])
    grid = np.linspace(2500, 150_000, 120)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, (v, c, lab) in enumerate(zip(names, (GREY, CYAN, PLUM), ('full return', 'reward to go', 'reward to go with a baseline'))):
        r = on_grid(out[6 * i:6 * i + 6], grid); band(ax, grid / 1000, r, c, lab)
        print(v, {k: r.mean(0)[np.argmin(abs(grid - k))].round(0) for k in (25e3, 50e3, 100e3, 150e3)}, 'seeds at end', r[:, -1].round())
    ax.axhline(500, color=MUTED, lw=.8, ls=':')
    ax.legend(frameon=False, loc='upper left'); ax.set(xlabel='environment steps, thousands', ylabel='steps balanced per episode', ylim=(0, 520))
    save(fig, '19g-reinforce-variants', 'Three versions of REINFORCE on CartPole')


def bandit():
    """Three arms paying exactly 6, 5, 4. Uniform softmax policy. Exact variance of the gradient estimate."""
    r, p = np.array([6., 5, 4]), np.ones(3) / 3
    for b in (0., 5.):
        g = np.array([(r[a] - b) * (np.eye(3)[a] - p) for a in range(3)])
        mean = p @ g; var = (p @ ((g - mean) ** 2)).sum()
        print('baseline', b, 'samples', g.round(3).tolist(), 'mean', mean.round(3), 'total variance', var.round(3))
    th = 0.1 * 6 * (np.eye(3)[2] * 0 + np.eye(3)[2] - p) * 4 / 6
    for b in (0., 5.):
        t = .3 * (4 - b) * (np.eye(3)[2] - p); q = np.exp(t) / np.exp(t).sum(); print('one step after arm C, baseline', b, t.round(3), q.round(3))


if __name__ == '__main__':
    bandit(); cartpole()
