"""Chapter 6 figures and numbers: Sarsa and Q-learning beside a cliff, and maximization bias."""
import numpy as np
from rl_fundamentals_style import *
from rl_fundamentals_dynamic_programming import C, MOVES, R, step


def control(kind, seed, episodes=500, alpha=.1, eps=.1):
    rng = np.random.default_rng(seed); Q = np.zeros((R, C, 4)); out = []
    act = lambda s: rng.integers(4) if rng.random() < eps else rng.choice(np.flatnonzero(Q[s] == Q[s].max()))
    for _ in range(episodes):
        s, done, total = (R - 1, 0), False, 0; a = act(s)
        while not done:
            s2, r, done = step(s, a); a2 = act(s2); nxt = Q[s2].max() if kind == 'q' else Q[s2][a2]
            Q[s][a] += alpha * (r + (0 if done else nxt) - Q[s][a]); s, a = s2, a2; total += r
        out.append(total)
    return np.array(out), Q


def path(Q):
    s, p = (R - 1, 0), [(R - 1, 0)]
    for _ in range(40):
        s, _, d = step(s, int(Q[s].argmax())); p.append(s)
        if d: break
    return p


def cliff():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9)); res = {}
    for k, c, n in (('q', PLUM, 'Q-learning'), ('sarsa', SAGE, 'Sarsa')):
        runs = [control(k, s) for s in range(200)]; m = np.mean([r[0] for r in runs], 0); res[k] = np.mean([r[1] for r in runs], 0)
        print(n, 'last 100 episodes', m[-100:].mean().round(1), 'greedy path of mean Q', path(res[k]))
        axs[0].plot(np.convolve(m, np.ones(10) / 10, 'valid'), color=c, lw=2, label=n)
        p = np.array(path(res[k])); axs[1].plot(p[:, 1] + (.06 if k == 'q' else -.06), p[:, 0], color=c, lw=3, marker='o', ms=4)
    axs[0].legend(frameon=False, loc='lower right'); axs[0].set(title='Reward while exploring', xlabel='episode', ylabel='reward per episode', ylim=(-60, 0))
    ax = axs[1]
    for c in range(1, C - 1): ax.add_patch(plt.Rectangle((c - .5, R - 1.5), 1, 1, fc=ROSE, ec='white', alpha=.6))
    ax.text(3, 3, 'cliff', ha='center', va='center'); ax.text(0, 3.32, 'start', ha='center'); ax.text(6, 3.32, 'goal', ha='center')
    ax.set(xlim=(-.5, C - .5), ylim=(R - .5, -.5), xticks=np.arange(-.5, C), yticks=np.arange(-.5, R), title='Route without exploration'); ax.grid(color='#dddddd'); ax.set_xticklabels([]); ax.set_yticklabels([]); ax.tick_params(length=0)
    save(fig, '19e-sarsa-and-q-learning', 'Sarsa and Q-learning beside a cliff')


def max_bias():
    rng = np.random.default_rng(0)
    for k in (2, 5, 10, 50):
        a, b = rng.normal(size=(100000, k)), rng.normal(size=(100000, k))
        print('actions', k, 'single max', a.max(1).mean().round(2), 'double', b[np.arange(100000), a.argmax(1)].mean().round(3))


if __name__ == '__main__':
    cliff(); max_bias()
