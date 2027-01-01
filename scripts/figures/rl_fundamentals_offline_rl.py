"""Chapter 12 figures and numbers: invented values outside the data, expectiles, stitching."""
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *

def true(a): return np.exp(-(a - .3) ** 2 / .18) - .15 * a ** 2


def fit_q(seed, cql):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); a = np.clip(rng.normal(-.45, .3, 200), -1.2, .2); r = true(a) + rng.normal(0, .1, 200)
    net = nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)); opt = torch.optim.Adam(net.parameters(), 3e-3)
    x, y = (torch.tensor(v, dtype=torch.float32)[:, None] for v in (a, r)); g = torch.linspace(-3, 3, 121)[:, None]
    for _ in range(2000):
        q = net(x); loss = ((q - y) ** 2).mean() + cql * (torch.logsumexp(net(g), 0).mean() - q.mean()); opt.zero_grad(); loss.backward(); opt.step()
    return a, r, net(g).detach().numpy()[:, 0]


def outside():
    g = np.linspace(-3, 3, 121)
    for cql in (0., .1):
        v = [x[2] for x in run_jobs([(fit_q, (s, cql)) for s in range(20)])]; best = np.array([g[q.argmax()] for q in v])
        print('cql', cql, 'outside the data', ((best > .25) | (best < -1.25)).mean(), 'true reward of choice', true(best).mean().round(2), 'predicted', np.mean([q.max() for q in v]).round(2), 'best possible', true(g).max().round(2))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True); s0 = 0
    for ax, cql, n in zip(axs, (0., .1), ('Ordinary regression', 'With a conservative penalty')):
        a, r, q = fit_q(s0, cql); ax.axvspan(-1.2, .2, color=GREY, alpha=.13, lw=0); ax.scatter(a, r, s=9, color=GREY); ax.plot(g, true(g), color=SAGE, lw=2, label='true reward'); ax.plot(g, q, color=PLUM, lw=2.2, label='learned value')
        i = q.argmax(); ax.scatter([g[i]], [q[i]], color=ROSE, s=80, zorder=4, edgecolor=INK, lw=.6, label='action chosen'); ax.set(title=n, xlabel='action', ylim=(-2.5, 2.5)); print(n, 'choice', g[i], 'pred', q[i].round(2), 'true', true(g[i]).round(2))
    axs[0].set_ylabel('reward'); axs[0].legend(frameon=False, fontsize=9, loc='lower center')
    save(fig, '19l-values-outside-the-data', 'Learned values outside the data')


def expectile(x, tau, it=500):
    m = x.mean()
    for _ in range(it): w = np.where(x > m, tau, 1 - tau); m = (w * x).sum() / w.sum()
    return m


def stitching():
    """Corridor states 0..8, goal at 8. Half the logs go 0->5 then back to 0; half start at 4 and reach 8."""
    D = []
    for k in range(200):
        seq = list(range(0, 6)) + list(range(4, -1, -1)) if k % 2 else list(range(4, 9))
        D += [(s, int(n > s), float(n == 8), n, n == 8) for s, n in zip(seq, seq[1:])]
    cnt = np.zeros((9, 2)); Q = np.zeros((9, 2))
    for s, a, *_ in D: cnt[s, a] += 1
    for _ in range(300):
        T, N = np.zeros((9, 2)), np.zeros((9, 2)); V = np.where(cnt > 0, Q, -np.inf).max(1); V[8] = 0
        for s, a, r, n, d in D: T[s, a] += r + (0 if d else .95 * V[n]); N[s, a] += 1
        Q = np.where(N > 0, T / np.maximum(N, 1), 0)
    bc = cnt / np.maximum(cnt.sum(1, keepdims=True), 1); rng = np.random.default_rng(0)
    def run(pol, n=2000):
        ok = 0
        for _ in range(n):
            s = 0
            for _ in range(12):
                s = max(0, s + (1 if rng.random() < pol[s] else -1))
                if s == 8: ok += 1; break
        return ok / n
    g = np.where(cnt > 0, Q, -np.inf).argmax(1)
    print('BC right-probs', bc[:, 1].round(2), 'success', run(bc[:, 1]), 'Q greedy', g, 'success', run(g.astype(float)))


if __name__ == '__main__':
    outside(); stitching(); x = np.array([0., 0, 0, 10])
    for t in (.5, .7, .9, .99): print('expectile', t, expectile(x, t).round(2), 'two point', 10 * t)
