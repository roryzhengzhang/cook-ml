"""Chapter 3 figures and numbers: bus stop values and grid world value iteration."""
import numpy as np
from rl_fundamentals_style import *


def bus():
    def iterate(p, n=400):
        v, hist = 0., [0.]
        for _ in range(n):
            v = max(-10, -1 + p * -3 + (1 - p) * v); hist.append(v)
        return hist
    for p in (.25, .1):
        h = iterate(p); print('bus p', p, np.round(h[:6], 3), 'limit', round(h[-1], 3), 'wait forever', -(1 + 3 * p) / p)
    h = iterate(.25)
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ax.plot(range(21), h[:21], color=PLUM, marker='o', ms=4.5, lw=2)
    ax.axhline(-7, color=SAGE, ls='--', lw=1.5); ax.text(20, -6.75, 'true value, -7', color=SAGE_T, ha='right')
    ax.set(xlabel='sweeps of value iteration', ylabel='estimated value of waiting', xticks=range(0, 21, 5), ylim=(-7.6, .4))
    save(fig, '19c-bus-stop-value-iteration', 'Value iteration at the bus stop')


MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
# Cliff grid: 4 rows, 7 columns. Start bottom left, goal bottom right, cliff between.
R, C = 4, 7


def step(s, a):
    r, c = s
    nr, nc = min(max(r + MOVES[a][0], 0), R - 1), min(max(c + MOVES[a][1], 0), C - 1)
    if nr == R - 1 and 0 < nc < C - 1:
        return (nr, nc), -100., True
    if (nr, nc) == (R - 1, C - 1):
        return (nr, nc), 0., True
    return (nr, nc), -1., False


def grid_values(slip, gamma=1.0):
    V = np.zeros((R, C)); pi = np.zeros((R, C), int)
    for sweep in range(10000):
        old = V.copy()
        for r in range(R):
            for c in range(C):
                if r == R - 1 and c > 0:
                    continue
                q = []
                for a in range(4):
                    total = 0.
                    for b, pr in ((a, 1 - slip), ((a + 1) % 4, slip / 2), ((a - 1) % 4, slip / 2)):
                        s2, rew, done = step((r, c), b)
                        total += pr * (rew + (0 if done else gamma * old[s2]))
                    q.append(total)
                V[r, c] = max(q); pi[r, c] = int(np.argmax(np.round(q, 8)))
        if abs(V - old).max() < 1e-9:
            break
    return V, pi, sweep


def grids():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('cookml_violet', VIOLET[::-1][1:] )
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, slip, t in zip(axs, (0., .2), ('Moves always work', 'One move in five slips sideways')):
        V, pi, n = grid_values(slip)
        print('grid slip', slip, 'sweeps', n, 'start', V[3, 0].round(2), 'pi start', pi[3, 0], '\n', V.round(1), '\n', pi)
        M = V.copy(); M[3, 1:] = np.nan
        ax.imshow(M, cmap=cmap, vmin=-25, vmax=0)
        for r in range(R):
            for c in range(C):
                if r == 3 and 0 < c < C - 1:
                    ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fc=ROSE, ec='white')); continue
                if r == 3 and c == C - 1:
                    ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fc='#cfe6d5', ec='white')); ax.text(c, r, 'goal', ha='center', va='center'); continue
                col = INK if V[r, c] > -12 else 'white'
                ax.text(c, r + .28, f'{V[r, c]:.1f}', ha='center', va='center', fontsize=8.5, color=col)
                d = MOVES[pi[r, c]]
                ax.annotate('', (c + d[1] * .27, r - .12 + d[0] * .2), (c - d[1] * .27, r - .12 - d[0] * .2), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.5))
        ax.text(3, 3, 'cliff', ha='center', va='center'); ax.text(-.44, 2.66, 'start', fontsize=7.5, color='white' if slip else INK); ax.set_title(t, fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
    save(fig, '19c-grid-world-values', 'Optimal values and moves beside a cliff')


if __name__ == '__main__':
    bus(); grids()
