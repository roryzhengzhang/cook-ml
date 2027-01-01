"""Chapter 1 figures and numbers: the learning loop and a robot learning a route."""
import numpy as np
from rl_fundamentals_style import *

# S start, G goal, # shelf, w wet floor
GRID = ['.......',
        '.##.##.',
        'S.www.G',
        '.##.##.',
        '.......']
H, W = len(GRID), len(GRID[0])
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
START, GOAL = (2, 0), (2, 6)


def step(s, a):
    """One move. A move costs 1, or 5 if it ends on wet floor."""
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if not (0 <= r < H and 0 <= c < W) or GRID[r][c] == '#':
        r, c = s
    return (r, c), (-5 if GRID[r][c] == 'w' else -1), (r, c) == GOAL


def train(seed, episodes=300, alpha=.5, eps=.1):
    """Q-learning with no discount. Returns every episode's path and total reward."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4)); paths, totals = [], []
    for _ in range(episodes):
        s, done, path, total = START, False, [START], 0
        while not done:
            best = np.flatnonzero(Q[s] == Q[s].max())
            a = rng.integers(4) if rng.random() < eps else rng.choice(best)
            s2, r, done = step(s, a)
            Q[s][a] += alpha * (r + (0 if done else Q[s2].max()) - Q[s][a])
            s = s2; path.append(s); total += r
        paths.append(path); totals.append(total)
    return paths, totals, Q


def greedy(Q):
    """Moves and total reward when the trained robot stops exploring."""
    s, n, total, done = START, 0, 0, False
    while not done and n < 100:
        s, r, done = step(s, int(Q[s].argmax())); n += 1; total += r
    return n, total


def loop():
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.set(xlim=(0, 10), ylim=(.6, 3.4)); ax.axis('off')
    box(ax, (.6, 1.3), 2.6, 1.4, 'Agent\nmakes the decisions', '#eadcf0')
    box(ax, (6.8, 1.3), 2.6, 1.4, 'Environment\neverything else', '#d9ecdd')
    arrow(ax, (3.3, 2.35), (6.7, 2.35), PLUM); arrow(ax, (6.7, 1.65), (3.3, 1.65), SAGE)
    ax.text(5, 2.55, 'action', ha='center', color=PLUM, fontsize=11.5)
    ax.text(5, 1.2, 'reward and new state', ha='center', color=SAGE_T, fontsize=11.5)
    save(fig, '19r-learning-loop', 'The reinforcement learning loop')


def draw(ax, path, title):
    fill = {'#': '#9aa0a6', 'w': '#cdeff7', 'S': '#eadcf0', 'G': '#d9ecdd'}
    for r in range(H):
        for c in range(W):
            ax.add_patch(plt.Rectangle((c, r), 1, 1, ec='#d5d5da', lw=.8, fc=fill.get(GRID[r][c], 'white')))
    rng = np.random.default_rng(3); p = np.array(path, float)[:, ::-1] + .5
    if len(path) > 25:
        p[1:-1] += rng.uniform(-.24, .24, (len(path) - 2, 2))
    ax.plot(p[:, 0], p[:, 1], color=PLUM, lw=1.2 if len(path) > 25 else 2.4, alpha=.85)
    for (r, c), name in ((START, 'start'), (GOAL, 'goal')):
        ax.text(c + .5, r + .24, name, ha='center', fontsize=9, color=INK)
    ax.set(xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[]); ax.set_aspect('equal')
    ax.spines[:].set_visible(False); ax.set_title(title, fontsize=11)


if __name__ == '__main__':
    loop()
    runs = [train(s) for s in range(500)]
    T = np.array([t for _, t, _ in runs]); L = np.array([[len(p) - 1 for p in ps] for ps, _, _ in runs])
    for e in (1, 2, 5, 10, 20, 30, 50, 100, 200, 300):
        print('attempt', e, 'mean total', round(T[:, e - 1].mean(), 1), 'moves', round(L[:, e - 1].mean(), 1))
    print('last 50 mean', T[:, -50:].mean())
    print('final routes (moves, total), count', np.unique([greedy(Q) for *_, Q in runs], axis=0, return_counts=True))
    ps, ts, _ = runs[0]
    print('robot 0', [(e, len(ps[e - 1]) - 1, ts[e - 1]) for e in (1, 2, 5, 10, 15, 20, 25, 30, 50, 100, 200, 300)])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, e in zip(axes, (1, 10, 50)):
        draw(ax, ps[e - 1], f'Attempt {e}: {len(ps[e - 1]) - 1} moves, total {ts[e - 1]}'.replace('-', '\u2212'))
    save(fig, '19r-learning-a-route', 'Routes taken by one robot as it learns')
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(np.arange(1, 101), T.mean(0)[:100], color=PLUM, lw=2.3)
    ax.axhline(-10, color=SAGE, ls='--', lw=1.5)
    ax.text(99, -8, 'best possible', ha='right', va='bottom', color=SAGE_T)
    ax.set(xlabel='attempt', ylabel='total reward', xlim=(1, 100), ylim=(None, 10))
    save(fig, '19r-learning-curve', 'Total reward per attempt, averaged over 500 robots')
