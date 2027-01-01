"""Chapter 1 figures and numbers: exploration strategies on ten-armed bandits."""
import numpy as np
from rl_fundamentals_style import *


def testbed(kind, runs=2000, steps=1000, arms=10, seed=0):
    rng = np.random.default_rng(seed); mu = rng.normal(0, 1, (runs, arms)); best = mu.max(1)
    Q, N, i = np.zeros((runs, arms)), np.zeros((runs, arms)), np.arange(runs); reg, opt = [], []
    for t in range(1, steps + 1):
        tie = rng.random((runs, arms)) * 1e-9
        if kind[0] == 'eps':
            a = (Q + tie).argmax(1); ex = rng.random(runs) < kind[1]; a = np.where(ex, rng.integers(arms, size=runs), a)
        elif kind[0] == 'ucb':
            a = np.where(N == 0, 1e9 + tie * 1e9, Q + kind[1] * np.sqrt(np.log(t) / np.maximum(N, 1))).argmax(1)
        else:   # Thompson sampling, prior N(0,1), noise variance 1
            a = (N * Q / (N + 1) + rng.normal(size=(runs, arms)) / np.sqrt(N + 1)).argmax(1)
        r = mu[i, a] + rng.normal(0, 1, runs); N[i, a] += 1; Q[i, a] += (r - Q[i, a]) / N[i, a]
        reg.append((best - mu[i, a]).mean()); opt.append((a == mu.argmax(1)).mean())
    return np.cumsum(reg), np.array(opt)


if __name__ == '__main__':
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    for k, c, n in ((('eps', 0), GREY, 'greedy'), (('eps', .1), ROSE, 'epsilon-greedy, 0.1'), (('ucb', 1.), CYAN, 'UCB'), (('ts',), PLUM, 'Thompson sampling')):
        R, O = testbed(k); print(n, 'regret', R[[99, 999]].round(1), 'best arm share', O[-1].round(3))
        axs[0].plot(R, color=c, lw=2.1, label=n); axs[1].plot(np.convolve(O, np.ones(10) / 10, 'valid') * 100, color=c, lw=2.1)
    axs[0].legend(frameon=False, fontsize=9); axs[0].set(title='Total regret', xlabel='pulls', ylabel='reward lost so far')
    axs[1].set(title='Best arm chosen', xlabel='pulls', ylabel='% of runs', ylim=(0, 100))
    save(fig, '19a-bandit-strategies', 'Four strategies on ten-armed bandits')
    q, n = 0, 0
    for r in (4, 2, 5): n += 1; q += (r - q) / n; print('incremental', round(q, 4))
    for m, c in ((3.6, 50), (3.2, 5)): print('ucb', m, c, round(m + np.sqrt(np.log(55) / c), 3), np.sqrt(np.log(55) / c).round(3))
