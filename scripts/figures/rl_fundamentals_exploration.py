"""Chapter 16 figures and numbers: epsilon-greedy and count bonuses on a long corridor."""
import numpy as np
from rl_fundamentals_style import *


def chain(n, kind, seed, cap=3000, gamma=.99, eps=.1, beta=.1):
    """One action moves forward, the other returns to the start. Reward only at the far end, n moves per episode.
    Both agents plan on the transitions they have seen. The count agent adds beta / sqrt(visits) and treats
    untried actions as the best thing possible."""
    rng = np.random.default_rng(seed); N, forward = np.zeros((n, 2)), rng.integers(2, size=n); idx = np.arange(n)
    nxt = np.zeros((n, 2), int); nxt[idx, forward] = idx + 1          # the world, revealed one visit at a time
    Q = np.zeros((n, 2))
    for ep in range(1, cap + 1):
        if kind == 'count':
            V = np.zeros(n + 1)
            for _ in range(300): Q = np.where(N > 0, beta / np.sqrt(np.maximum(N, 1)) + gamma * V[nxt], 100.); V[:n] = Q.max(1)
        s = 0
        for _ in range(n):
            a = int(rng.integers(2)) if kind == 'eps' and rng.random() < eps else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            N[s, a] += 1; s = nxt[s, a]
            if s == n: return ep
    return cap


if __name__ == '__main__':
    L = [4, 6, 8, 10, 12, 14, 20, 30]; out = np.array(run_jobs([(chain, (n, k, s)) for k in ('eps', 'count') for n in L for s in range(20)])).reshape(2, len(L), 20)
    fig, ax = plt.subplots(figsize=(8, 4)); med = np.median(out, 2); print('lengths', L); print('eps', med[0], 'found', (out[0] < 3000).mean(1)); print('count', med[1], 'found', (out[1] < 3000).mean(1)); print('random 2^n', [2 ** n for n in L])
    for m, c, tc, n in ((med[0], ROSE, ROSE_T, 'epsilon-greedy'), (med[1], PLUM, PLUM, 'count bonus')): ax.plot(L, m, color=c, marker='o', lw=2.2, label=n)
    ax.axhline(3000, color=MUTED, ls=':', lw=1); ax.text(30, 3900, 'episode limit', ha='right', color=MUTED, fontsize=9); ax.set_yscale('log'); ax.set_ylim(2.5, 7000); ax.legend(frameon=False, loc='lower right'); ax.set(xlabel='length of the corridor', ylabel='episodes before the first reward')
    save(fig, '19o-corridor-exploration', 'Time to the first reward in a corridor')
