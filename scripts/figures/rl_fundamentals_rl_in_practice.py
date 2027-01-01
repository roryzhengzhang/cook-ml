"""Chapter 18 figures and numbers: how often identical algorithms look different."""
import itertools
import numpy as np
from rl_fundamentals_style import *
from rl_fundamentals_policy_gradients import reinforce

if __name__ == '__main__':
    out = run_jobs([(reinforce, ('togo', 100 + s, 60_000)) for s in range(40)]); g = np.linspace(3000, 60_000, 80); r = on_grid(out, g); f = r[:, -10:].mean(1)
    print('final scores', np.sort(f).round(), 'mean', f.mean().round(), 'sd', f.std().round()); rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); axs[0].plot(g / 1000, r.T, color=GREY, lw=.8, alpha=.6); axs[0].plot(g / 1000, r.mean(0), color=PLUM, lw=2.6); axs[0].set(title='Forty seeds', xlabel='environment steps, thousands', ylabel='steps balanced per episode')
    ks = [1, 3, 5, 10, 20]; gaps = []
    for k in ks:
        d = [abs(f[p[:k]].mean() - f[p[k:2 * k]].mean()) / f.mean() * 100 for p in (rng.permutation(40) for _ in range(20000))]; gaps.append(np.median(d)); print('seeds', k, 'median gap %', np.median(d).round(1), 'gap > 20%', np.mean(np.array(d) > 20).round(3), 'p90', np.quantile(d, .9).round(1))
    axs[1].plot(range(5), gaps, color=ROSE, marker='o', lw=2.2); axs[1].set_xticks(range(5), ks); axs[1].set(title='Typical false difference', xlabel='seeds per group', ylabel='median gap, % of the mean', ylim=(0, None)); save(fig, '19q-seed-variation', 'The same algorithm with different seeds')
