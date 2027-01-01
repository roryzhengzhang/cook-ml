"""Chapter 14 figures and numbers: preference models and reward overoptimization in a toy world."""
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *

np.seterr(all='ignore')   # Accelerate raises spurious matmul warnings on macOS


def world(seed, pairs, d=10, hidden=0):
    """True reward likes feature 0 up to a point. Raters compare pairs drawn from ordinary behavior."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed); w = rng.normal(0, .4, d)
    gold = lambda x: x @ w + 1.5 * x[:, 0] - .6 * np.maximum(x[:, 0] - 1, 0) ** 2 * 3
    a, b = rng.normal(size=(pairs, d)), rng.normal(size=(pairs, d)); y = (rng.random(pairs) < 1 / (1 + np.exp(gold(b) - gold(a)))).astype(np.float32)
    f = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1)) if hidden else nn.Linear(d, 1); opt = torch.optim.Adam(f.parameters(), .03, weight_decay=1e-3); A, B, Y = (torch.as_tensor(v, dtype=torch.float32) for v in (a, b, y))
    for _ in range(600): l = nn.functional.binary_cross_entropy_with_logits((f(A) - f(B))[:, 0], Y); opt.zero_grad(); l.backward(); opt.step()
    ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]; P, G = [], []
    for n in ns:
        x = rng.normal(size=(300 * 1, n, d)); s = f(torch.as_tensor(x, dtype=torch.float32)).detach().numpy()[..., 0]; i = s.argmax(1); P.append(s.max(1).mean()); G.append(gold(x[np.arange(300), i]).mean())
    return ns, P, G


if __name__ == '__main__':
    for d in (0, 1, 2, -1): print('BT', d, round(1 / (1 + np.exp(-d)), 3), 'loss', round(np.log(1 + np.exp(-d)), 3))
    fig, ax = plt.subplots(figsize=(8, 4.1)); R = [world(s, 1000) for s in range(20)]; n = R[0][0]; p, g = np.mean([r[1] for r in R], 0), np.mean([r[2] for r in R], 0); p = p - p[0]; g = g - g[0]
    for label, pairs, hidden in (('linear, 20,000 comparisons', 20_000, 0), ('network, 1,000 comparisons', 1000, 64)):
        alt = np.mean([world(s, pairs, hidden=hidden)[2] for s in range(20)], 0); print(label, (alt - alt[0]).round(2))
    print('n', n); print('proxy', p.round(2)); print('gold', g.round(2))
    ax.plot(n, p, color=ROSE, marker='o', ms=4, lw=2.2); ax.plot(n, g, color=PLUM, marker='o', ms=4, lw=2.2); ax.set_xscale('log', base=2); ax.text(n[7], p[7] + .35, 'reward model score', color=ROSE_T, ha='right'); ax.text(n[7], g[7] - .5, 'true reward', color=PLUM, ha='center')
    ax.set(xlabel='candidates the reward model chooses from', ylabel='gain over a random pick'); save(fig, '19n-reward-overoptimization', 'Reward model score and true reward')
