"""Chapter 12 figures and numbers: conflicting demonstrations, drift, and DAgger on a simulated road."""
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *

T = 200


def expert(s):
    """Steer against the offset and heading, harder when far from the center."""
    return np.clip(-1.2 * s[..., 0] - 2.2 * s[..., 1] - .8 * s[..., 0] ** 3, -2, 2)


def drive(policy, n, rng, noise=.1, mix=None):
    """Offset e and heading h. The car leaves the road when |e| > 1. Returns states, alive mask."""
    s = np.stack([rng.normal(0, .05, n), rng.normal(0, .02, n)], 1)
    S, A = [], []
    alive = np.ones(n, bool)
    for t in range(T):
        S.append(s.copy()); A.append(alive.copy())
        a = policy(s)
        h = s[:, 1] + .1 * a + rng.normal(0, noise, n) * .3
        e = s[:, 0] + .1 * 3 * np.sin(h)
        s = np.stack([e, h], 1); alive &= np.abs(e) <= 1
    return np.array(S), np.array(A), alive


def fit(X, Y, seed, epochs=1500):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    x, y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)[:, None]
    for _ in range(epochs):
        loss = ((net(x) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda s: net(torch.tensor(s, dtype=torch.float32)).detach().numpy()[:, 0]


def one_seed(seed, label_noise=.6, per_round=40, rounds=6):
    """BC and DAgger get the same number of expert labels. Labels carry the noise of a human hand."""
    rng = np.random.default_rng(seed)
    lab = lambda s: expert(s) + rng.normal(0, label_noise, len(s))
    def sample(policy):
        S, A, _ = drive(policy, 1, rng); X = S[:, 0][A[:, 0]]
        return X[rng.choice(len(X), min(per_round, len(X)), replace=False)]
    evaluate = lambda p: drive(p, 300, np.random.default_rng(999))[2].mean()
    X0 = sample(expert); Y0 = lab(X0)
    bX, bY, dX, dY = X0, Y0, X0, Y0
    bc, dg = [], []
    for k in range(rounds):
        pb, pd = fit(bX, bY, seed), fit(dX, dY, seed)
        bc.append(evaluate(pb)); dg.append(evaluate(pd))
        n = sample(expert); bX, bY = np.r_[bX, n], np.r_[bY, lab(n)]
        n = sample(pd); dX, dY = np.r_[dX, n], np.r_[dY, lab(n)]
    return bc, dg


def dagger():
    print('expert stays on road', drive(expert, 2000, np.random.default_rng(5))[2].mean())
    res = np.array(run_jobs([(one_seed, (s,)) for s in range(16)]))
    bc, dg = res[:, 0] * 100, res[:, 1] * 100
    x = 40 * np.arange(1, bc.shape[1] + 1)
    print('labels', x); print('BC', bc.mean(0).round(1)); print('DAgger', dg.mean(0).round(1))
    fig, ax = plt.subplots(figsize=(8, 4))
    for y, c, tc, n in ((bc, GREY, MUTED, 'behavior cloning'), (dg, PLUM, PLUM, 'DAgger')):
        se = y.std(0) / 4
        ax.fill_between(x, y.mean(0) - se, y.mean(0) + se, color=c, alpha=.2, lw=0)
        ax.plot(x, y.mean(0), color=c, marker='o', lw=2.2, label=n)
    ax.legend(frameon=False, loc='lower right')
    ax.set(xlabel='expert labels collected', ylabel='drives that stay on the road, %', ylim=(0, 104), xticks=x)
    save(fig, '19k-dagger-and-behavior-cloning', 'DAgger and behavior cloning with equal labels')


def compounding():
    t = np.arange(0, 201)
    for p in (.01, .001):
        print('no-mistake prob', p, (1 - p) ** 100, (1 - p) ** 200)


def conflicting():
    rng = np.random.default_rng(0)
    left = rng.random(400) < .5
    a = np.where(left, rng.normal(-1, .18, 400), rng.normal(1, .18, 400))
    print('mean action', a.mean().round(3), 'share within .4 of zero', (abs(a) < .4).mean())
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    g = np.linspace(-2, 2, 400); m, s = a.mean(), a.std()
    for ax, dens, c, n in ((axs[0], np.exp(-(g - m) ** 2 / 2 / s ** 2) / s / 2.5066, ROSE, 'One Gaussian'), (axs[1], None, SAGE, 'Mixture of two Gaussians')):
        ax.hist(a, 40, density=True, color='#d8d8d8')
        if dens is None:
            dens = sum(w.mean() * np.exp(-(g - a[w].mean()) ** 2 / 2 / a[w].var()) / a[w].std() / 2.5066 for w in (left, ~left))
        ax.plot(g, dens, color=c, lw=2.4); ax.axvspan(-.4, .4, color=ROSE, alpha=.13, lw=0)
        ax.text(0, 1.32, 'tree', ha='center', color=ROSE_T)
        ax.set(title=n, xlabel='steering action', ylabel='density', ylim=(0, 1.45))
    save(fig, '19k-conflicting-demonstrations', 'Two action models fitted to conflicting demonstrations')
    print('gaussian prob of tree', np.mean(abs(rng.normal(m, s, 200000)) < .4))


if __name__ == '__main__':
    compounding(); conflicting(); dagger()
