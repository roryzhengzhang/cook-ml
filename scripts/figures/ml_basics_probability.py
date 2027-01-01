"""Figures for Machine Learning Fundamentals, chapter 1 (Probability and Statistics).

Run from the repo root:  python3 scripts/figures/ml_basics_probability.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

from ml_basics_style import PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save


def distributions():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    k = np.arange(0, 11)
    p = binom.pmf(k, 10, .3)
    axs[0].bar(k, p, color=PLUM, width=.75)
    axs[0].set(title='Rainy days out of ten', xlabel='rainy days', ylabel='probability', xticks=k)
    x = np.linspace(145, 195, 400)
    axs[1].plot(x, norm.pdf(x, 170, 7), color=PLUM, lw=2.3)
    m = (x >= 170) & (x <= 180)
    axs[1].fill_between(x[m], norm.pdf(x[m], 170, 7), color=ROSE, alpha=.6, lw=0)
    axs[1].set(title='Height', xlabel='height, cm', ylabel='density', ylim=(0, None))
    print('rainy days: P(3)', p[3].round(3), 'P(0)', p[0].round(3), 'sum', p.sum().round(6))
    print('height between 170 and 180', (norm.cdf(180, 170, 7) - .5).round(3))
    save(fig, '18n-two-distributions', 'A count and a measurement')


def density_heights():
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, b, c, t in ((axs[0], .5, PLUM, PLUM), (axs[1], 2, ROSE, ROSE_T)):
        h = 1 / b
        ax.fill_between([0, b], [h, h], color=c, alpha=.35, lw=0)
        ax.plot([-.25, 0, 0, b, b, 2.25], [0, 0, h, h, 0, 0], color=c, lw=2.3)
        ax.axhline(1, color='#8a8a8a', lw=1, ls='--')
        ax.set(title=f'Any value from 0 to {b}', xlabel='value', ylabel='density', xlim=(-.25, 2.25), ylim=(0, 2.3), xticks=[0, .5, 1, 1.5, 2], yticks=[0, .5, 1, 1.5, 2])
        ax.yaxis.set_tick_params(labelleft=True)
        print('uniform to', b, 'height', h, 'area', h * b)
    axs[0].text(.58, 1.5, 'area = 2 × 0.5 = 1', color=PLUM)
    axs[1].text(1, .22, 'area = 0.5 × 2 = 1', color=ROSE_T, ha='center')
    save(fig, '18n-density-above-one', 'Two densities with the same area')


def spread():
    for n, w in (('A', [8, 9, 10, 11, 12]), ('B', [1, 2, 10, 18, 19])):
        print('bus', n, 'mean', np.mean(w), 'variance', np.var(w), 'sd', np.std(w).round(2), 'sd n-1', np.std(w, ddof=1).round(2))
    print('normal within 1, 2, 3 sd', [(2 * norm.cdf(s) - 1).round(4) for s in (1, 2, 3)])
    print('z of 184', (184 - 170) / 7, 'share taller', norm.sf(2).round(4))


def dependence():
    rl, r, dl, d = 20, 50, 15, 150
    print('late', (rl + dl) / (r + d), 'late|rain', rl / r, 'late|dry', dl / d, 'rain|late', round(rl / (rl + dl), 3), 'both', rl / (r + d), 'product', r / (r + d) * rl / r)
    print('ten spam-free flips', .5 ** 10, 'two disks', .01 ** 2)


def sampling():
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for n, c in ((25, ROSE), (400, PLUM)):
        s = rng.binomial(n, .6, 20000) / n
        print('poll', n, 'formula sd', np.sqrt(.24 / n).round(4), 'simulated', s.std().round(4), 'middle 95%', np.percentile(s, [2.5, 97.5]).round(3))
    k = np.arange(26)
    axs[0].bar(k / 25 * 100, binom.pmf(k, 25, .6) / 4, width=4, edgecolor='white', lw=1, color=ROSE)
    k = np.arange(401)
    q = binom.pmf(k, 400, .6).reshape(-1)
    b = np.add.reduceat(q, np.arange(0, 401, 4))
    axs[0].step(np.arange(0, 401, 4) / 4 + .375, b, color=PLUM, lw=2.2, where='mid')
    axs[0].text(43, .03, '25 people', color=ROSE_T, ha='right')
    axs[0].text(65, .12, '400 people', color=PLUM)
    axs[0].set(title='Polls of 25 and of 400 people', xlabel='share saying yes, %', ylabel='density', xlim=(25, 95))
    w = rng.exponential(10, (20000, 40))
    a = w.mean(1)
    bins = np.linspace(0, 40, 81)
    axs[1].hist(w[:, 0], bins, density=True, color=SAGE, alpha=.5)
    axs[1].hist(a, bins, density=True, color=PLUM, alpha=.75)
    axs[1].text(21, .03, 'single waits', color=SAGE_T)
    axs[1].text(14, .2, 'averages of 40', color=PLUM)
    axs[1].set(title='Waiting times and their averages', xlabel='minutes', ylabel='density', xlim=(0, 40))
    print('waits sd', w[:, 0].std().round(2), 'averages sd', a.std().round(2), 'formula', round(10 / np.sqrt(40), 2), 'averages within 2 se', np.mean(np.abs(a - 10) < 2 * 10 / np.sqrt(40)).round(3))
    save(fig, '18n-sampling-error', 'How averages settle down')


def coin():
    print('55% coin misses the 5% cutoff (61+ or 39-)', (binom.cdf(60, 100, .55) - binom.cdf(39, 100, .55)).round(3))
    print('60+ or 40- heads of 100', (2 * binom.sf(59, 100, .5)).round(4), '600+ of 1000 two-sided', 2 * binom.sf(599, 1000, .5))


if __name__ == '__main__':
    for f in (distributions, density_heights, spread, dependence, sampling, coin):
        print(f'-- {f.__name__}')
        f()
