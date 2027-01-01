"""Chapter 13 figures and numbers: Dyna on a grid, model error over time, planning on Pendulum."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *

WALLS = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}


def dyna(n, seed, episodes=40, alpha=.1, gamma=.95, eps=.1):
    rng = np.random.default_rng(seed); Q = np.zeros((6, 9, 4)); M = {}; out = []; mv = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    for _ in range(episodes):
        s, k = (2, 0), 0
        while s != (0, 8):
            a = int(rng.integers(4)) if rng.random() < eps else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            t = (min(max(s[0] + mv[a][0], 0), 5), min(max(s[1] + mv[a][1], 0), 8)); t = s if t in WALLS else t; r = float(t == (0, 8))
            Q[s][a] += alpha * (r + gamma * Q[t].max() * (1 - r) - Q[s][a]); M[s, a] = (r, t); ks = list(M)
            for i in rng.integers(len(ks), size=n):
                (x, b), (rr, y) = ks[i], M[ks[i]]; Q[x][b] += alpha * (rr + gamma * Q[y].max() * (1 - rr) - Q[x][b])
            s, k = t, k + 1
        out.append(k)
    return out


def dyna_fig():
    out = run_jobs([(dyna, (n, s)) for n in (0, 5, 50) for s in range(20)]); fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (n, c) in enumerate(((0, GREY), (5, CYAN), (50, PLUM))):
        m = np.mean(out[20 * i:20 * i + 20], 0); ax.plot(range(2, 41), m[1:], color=c, lw=2.2, label=f'{n} imagined updates per real step'); print('dyna', n, m[[1, 2, 4, 9, 39]].round(1), 'total steps', m.sum().round())
    ax.legend(frameon=False); ax.set(xlabel='episode', ylabel='steps to reach the goal', ylim=(0, None)); save(fig, '19m-dyna', 'Dyna with different amounts of imagined practice')


def cost(o, a):
    return torch.atan2(o[..., 1], o[..., 0]) ** 2 + .1 * o[..., 2] ** 2 + .001 * a[..., 0] ** 2


class Ensemble(nn.Module):
    def __init__(self, k=5, h=128):
        super().__init__(); self.W = nn.ParameterList(); self.B = nn.ParameterList()
        for i, o in ((4, h), (h, h), (h, 3)): self.W.append(nn.Parameter(torch.randn(k, i, o) / i ** .5)); self.B.append(nn.Parameter(torch.zeros(k, 1, o)))

    def forward(self, o, a):   # (k, n, 3), (k, n, 1)
        x = torch.cat([o * torch.tensor([1., 1, 1 / 8]), a / 2], -1)
        for j, (w, b) in enumerate(zip(self.W, self.B)): x = x @ w + b; x = torch.nn.functional.silu(x) if j < 2 else x
        return o + x * torch.tensor([.3, .3, 1.])


def train(m, opt, D, rng, it=300):
    for _ in range(it):
        b = torch.as_tensor(D[rng.integers(0, len(D), (5, 128))]); w = torch.tensor([.3, .3, 1.])
        l = (((m(b[..., :3], b[..., 3:4]) - b[..., 4:]) / w) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()


@torch.no_grad()
def plan(m, o, mu, n=200, H=20, iters=3, elite=20):
    sd = torch.full((H,), 1.5); o0 = torch.as_tensor(o).expand(5, n, 3)
    for _ in range(iters):
        A = (mu + sd * torch.randn(n, H)).clamp(-2, 2); s, J = o0, 0
        for h in range(H): a = A[:, h, None].expand(5, n, 1); J = J + cost(s, a); s = m(s, a)
        e = A[J.mean(0).argsort()[:elite]]; mu, sd = e.mean(0), e.std(0) + .05
    return mu


def mpc(seed, episodes=12):
    env = gym.make('Pendulum-v1'); torch.manual_seed(seed); rng = np.random.default_rng(seed); m = Ensemble(); opt = torch.optim.Adam(m.parameters(), 2e-3); D, ys = [], []
    for ep in range(episodes):
        o, _ = env.reset(seed=seed * 100 + ep); tot, mu = 0., torch.zeros(20)
        for _ in range(200):
            if ep == 0: a = rng.uniform(-2, 2, 1).astype(np.float32)
            else: mu = plan(m, o, mu); a = mu[:1].numpy(); mu = torch.cat([mu[1:], torch.zeros(1)])
            o2, r, *_ = env.step(a); D.append(np.r_[o, a, o2].astype(np.float32)); tot += r; o = o2
        ys.append(tot); train(m, opt, np.array(D), rng)
    # Open-loop error: roll the model and the real system with the same random actions.
    err = []
    with torch.no_grad():
        for k in range(100):
            o, _ = env.reset(seed=9000 + k); s = torch.as_tensor(o).expand(5, 1, 3); e = []
            for _ in range(40):
                a = rng.uniform(-2, 2, 1).astype(np.float32); o, *_ = env.step(a); s = m(s, torch.as_tensor(a).expand(5, 1, 1)); d = np.arctan2(o[1], o[0]) - np.arctan2(s[0, 0, 1], s[0, 0, 0]).item(); e.append(abs((d + np.pi) % (2 * np.pi) - np.pi))
            err.append(e)
    return [200 * (i + 1) for i in range(episodes)], ys, np.degrees(np.mean(err, 0))


def pendulum():
    from rl_fundamentals_continuous_control import sac
    a = run_jobs([(mpc, (s,)) for s in range(5)] + [(sac, (s,)) for s in range(5)]); g = np.linspace(200, 2400, 12); g2 = np.linspace(200, 10000, 60)
    r, q = on_grid([x[:2] for x in a[:5]], g), on_grid(a[5:], g2); e = np.mean([x[2] for x in a[:5]], 0)
    print('mpc', r.mean(0).round(), 'sac', q.mean(0)[::6].round()); print('angle error deg at 1,5,10,20,40', e[[0, 4, 9, 19, 39]].round(2))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); axs[0].plot(range(1, 41), e, color=ROSE, lw=2.3); axs[0].set(title='Prediction error', xlabel='steps predicted ahead', ylabel='average angle error, degrees', ylim=(0, None))
    band(axs[1], g / 1000, r, PLUM, 'planning with a learned model'); band(axs[1], g2 / 1000, q, GREY, 'SAC, no model'); axs[1].legend(frameon=False, loc='lower right'); axs[1].set(title='Score', xlabel='environment steps, thousands', ylabel='reward per episode')
    save(fig, '19m-planning-with-a-learned-model', 'A learned model of the pendulum')


if __name__ == '__main__':
    dyna_fig(); pendulum()
