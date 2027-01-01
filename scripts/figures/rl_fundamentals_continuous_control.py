"""Chapter 10 figures and numbers: SAC and PPO on Pendulum."""
import copy
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *


def sac(seed, total=10_000, gamma=.99, lr=1e-3, tau=.005, batch=128):
    env = gym.make('Pendulum-v1'); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mk = lambda i, o: nn.Sequential(nn.Linear(i, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, o))
    actor, q1, q2 = mk(3, 2), mk(4, 1), mk(4, 1); t1, t2 = copy.deepcopy(q1), copy.deepcopy(q2)
    la = torch.zeros((), requires_grad=True); oa = torch.optim.Adam(actor.parameters(), lr); oq = torch.optim.Adam([*q1.parameters(), *q2.parameters()], lr); ol = torch.optim.Adam([la], lr)

    def sample(o):
        m, s = actor(o).chunk(2, -1); s = s.clamp(-5, 2); d = torch.distributions.Normal(m, s.exp()); u = d.rsample(); a = torch.tanh(u)
        return a, (d.log_prob(u) - torch.log(1 - a ** 2 + 1e-6)).sum(-1, keepdim=True)
    buf = np.zeros((total, 8), np.float32); o, _ = env.reset(seed=seed); ep, xs, ys = 0., [], []
    for t in range(total):
        with torch.no_grad(): a = rng.uniform(-1, 1, 1) if t < 500 else sample(torch.as_tensor(o))[0].numpy()
        o2, r, te, tr, _ = env.step(2 * np.asarray(a, np.float32)); buf[t] = np.r_[o, a, r / 10, o2]; ep += r; o = o2
        if te or tr: xs.append(t + 1); ys.append(ep); ep = 0.; o, _ = env.reset()
        if t >= 500:
            B = torch.as_tensor(buf[rng.integers(0, t + 1, batch)]); s, ac, rw, s2 = B[:, :3], B[:, 3:4], B[:, 4:5], B[:, 5:]; al = la.exp().detach()
            with torch.no_grad():
                a2, l2 = sample(s2); x = torch.cat([s2, a2], 1); y = rw + gamma * (torch.min(t1(x), t2(x)) - al * l2)
            x = torch.cat([s, ac], 1); lq = ((q1(x) - y) ** 2).mean() + ((q2(x) - y) ** 2).mean(); oq.zero_grad(); lq.backward(); oq.step()
            an, ln = sample(s); x = torch.cat([s, an], 1); lp = (al * ln - torch.min(q1(x), q2(x))).mean(); oa.zero_grad(); lp.backward(); oa.step()
            ll = -(la * (ln.detach() - 1)).mean(); ol.zero_grad(); ll.backward(); ol.step()
            with torch.no_grad():
                for q, tq in ((q1, t1), (q2, t2)):
                    for p, tp in zip(q.parameters(), tq.parameters()): tp.mul_(1 - tau).add_(tau * p)
    return xs, ys


if __name__ == '__main__':
    from rl_fundamentals_ppo import ppo
    out = run_jobs([(sac, (s,)) for s in range(5)] + [(ppo, ('Pendulum-v1', s, 200_000, 8, 256, 10, 256, .95, .95)) for s in range(5)])
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for o, c, n, lo, hi in ((out[:5], PLUM, 'SAC', 200, 10_000), (out[5:], SAGE, 'PPO', 2048, 200_000)):
        g = np.geomspace(lo, hi, 80); r = on_grid(o, g); band(ax, g, r, c, n)
        m = r.mean(0); print(n, 'first above -250 at', g[np.argmax(m > -250)].round(), 'end', r[:, -1].round(), {int(k): m[np.argmin(abs(g - k))].round() for k in (2000, 4000, 10000, 50000, 100000, 200000)})
    ax.set_xscale('log'); ax.legend(frameon=False, loc='lower right'); ax.set(xlabel='environment steps, log scale', ylabel='reward per episode')
    save(fig, '19j-sac-and-ppo', 'SAC and PPO on the pendulum task')
    for al in (1., .2): print('soft policy alpha', al, 1 / (1 + np.exp(-1 / al)), 'soft value', al * np.log(np.exp(1 / al) + 1))
