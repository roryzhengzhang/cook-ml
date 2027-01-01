"""Chapter 5 figures and numbers: Monte Carlo, TD and n-step targets."""
import numpy as np
from rl_fundamentals_style import *


def random_walk():
    """19 states, ends pay -1 (left) and +1 (right). RMS error of values after 10 episodes, 200 repeats."""
    S = 19; true = np.arange(-S + 1, S, 2) / (S + 1)
    ns, alphas = [1, 2, 4, 8, 16, 64], np.linspace(.05, 1, 20)
    best = {}
    for n in ns:
        for al in alphas:
            e = []
            for rep in range(100):
                rng = np.random.default_rng(rep); V = np.zeros(S + 2)
                for ep in range(10):
                    path = [S // 2 + 1]
                    while 0 < path[-1] < S + 1: path.append(path[-1] + (1 if rng.random() < .5 else -1))
                    L = len(path) - 1; R = -1. if path[-1] == 0 else 1.
                    for t in range(L):
                        end = t + n
                        G = R if end >= L else V[path[end]]
                        V[path[t]] += al * (G - V[path[t]])
                    e.append(np.sqrt(((V[1:-1] - true) ** 2).mean()))
                best.setdefault((n, al), []).append(np.mean(e[-10:]))
    t = {n: min(np.mean(best[n, al]) for al in alphas) for n in ns}
    print('n-step best error', {k: round(v, 3) for k, v in t.items()})
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.plot(range(len(ns)), [t[n] for n in ns], color=PLUM, marker='o', lw=2.2)
    ax.set_xticks(range(len(ns)), ['1', '2', '4', '8', '16', '64'])
    ax.set(xlabel='steps of real reward before the estimate takes over, n', ylabel='average error, ten episodes', ylim=(0, None))
    save(fig, '19d-n-step-error', 'Value error for different n-step targets')


if __name__ == '__main__':
    random_walk()
