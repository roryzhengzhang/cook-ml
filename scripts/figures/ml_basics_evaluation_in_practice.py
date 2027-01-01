"""Figures for Machine Learning Fundamentals, chapter 6 (Evaluation in Practice).

Run from the repo root:  python3 scripts/figures/ml_basics_evaluation_in_practice.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

from ml_basics_style import CYAN, CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save


def bootstrap():
    a = np.repeat([1, 0, 1, 0], [436, 18, 4, 42])
    b = np.repeat([1, 1, 0, 0], [436, 18, 4, 42])
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 500, size=(10000, 500))
    sa, sb = a[rows].mean(1), b[rows].mean(1)
    for n, s, v in (('A', sa, a.mean()), ('B', sb, b.mean()), ('B-A', sb - sa, (b - a).mean())):
        print(n, v.round(4), np.percentile(s, [2.5, 97.5]).round(4), 'below or at zero', (s <= 0).mean())
    print('share of rows left out of a resample', np.mean([1 - len(np.unique(r)) / 500 for r in rows[:500]]).round(3))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    w = np.ones(10000) / 100
    bins = np.arange(82.9, 95.2, .4)
    axs[0].hist(100 * sa, bins, weights=w, color=SAGE, alpha=.55)
    axs[0].hist(100 * sb, bins, weights=w, color=PLUM, alpha=.55)
    axs[0].text(86.2, 9.6, 'model A', color=SAGE_T, ha='right', fontsize=11)
    axs[0].text(92.2, 9.6, 'model B', color=PLUM, fontsize=11)
    axs[0].set(title='Each model', xlabel='accuracy, percent', ylabel='percent of resamples', ylim=(0, 15.5))
    d = 100 * (sb - sa)
    axs[1].hist(d, np.arange(-1.1, 6.8, .4), weights=w, color=CYAN, alpha=.7)
    lo, hi = np.percentile(d, [2.5, 97.5])
    top = 19
    axs[1].plot([lo, hi], [top, top], color=CYAN_T, lw=2.5)
    axs[1].text((lo + hi) / 2, top + .6, f'95% interval, {lo:.1f} to {hi:.1f}', color=CYAN_T, ha='center')
    axs[1].axvline(0, color=INK, lw=1, ls=':')
    axs[1].text(-.12, 15, 'no\ndifference', ha='right', color=MUTED, fontsize=9.5)
    axs[1].set(title='Difference on the same resamples', xlabel='accuracy of B minus A, percentage points',
               ylabel='percent of resamples', ylim=(0, 21.5), xlim=(-1.6, 6.8))
    save(fig, '18m-bootstrap-comparison', 'Bootstrap accuracy of two spam filters')


def groups():
    print('overall before', (900 * .95 + 100 * .70) / 1000, 'after', (500 * .96 + 500 * .74) / 1000)
    z, n, ph = 1.96, 20, .9
    c, h = (ph + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(ph * (1 - ph) / n + z * z / 4 / n / n) / (1 + z * z / n)
    print('Wilson interval for 18 of 20', round(c - h, 3), round(c + h, 3))


def ab():
    n, a, b = 10000, .050, .056
    se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    print('A/B diff', round(b - a, 4), 'interval', round(b - a - 1.96 * se, 4), round(b - a + 1.96 * se, 4))
    n = 40000
    se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    print('same rates, 40,000 each', round(b - a - 1.96 * se, 4), round(b - a + 1.96 * se, 4))
    rng = np.random.default_rng(3)
    runs, days, per = 20000, 28, 1000
    A, B = (rng.binomial(per, .05, (runs, days)).cumsum(1) for _ in range(2))
    m = per * np.arange(1, days + 1)
    pa, pb = A / m, B / m
    pool = (pa + pb) / 2
    sig = np.abs(pa - pb) / np.sqrt(2 * pool * (1 - pool) / m) > 1.96
    ever = np.maximum.accumulate(sig, 1).mean(0) * 100
    print('looking once at day 28', (sig[:, -1].mean() * 100).round(1), 'daily: day 7', ever[6].round(1), 'day 14', ever[13].round(1), 'day 28', ever[-1].round(1))
    fig, ax = plt.subplots(figsize=(8, 3.9))
    x = np.arange(1, days + 1)
    ax.plot(x, ever, color=ROSE, lw=2.4)
    ax.plot(x, sig.mean(0) * 100, color=PLUM, lw=2.4)
    ax.text(28, ever[-1] + 1.3, 'stop at the first significant day', color=ROSE_T, ha='right')
    ax.text(28, 6.6, 'look once, on that day', color=PLUM, ha='right')
    ax.set(xlabel='length of the test, days', ylabel='false wins, % of tests', ylim=(0, 32), xlim=(1, 28.4))
    save(fig, '18m-peeking', 'False wins when nothing has changed')


def drift():
    """The rule linking two features to the label turns a little every month."""
    def month(m, n, rng):
        x = rng.normal(size=(n, 2))
        a = np.deg2rad(7 * m)
        return x, (rng.random(n) < 1 / (1 + np.exp(-3 * (x @ [np.cos(a), np.sin(a)])))).astype(int)
    out = []
    for s in range(20):
        rng = np.random.default_rng(s)
        old = LogisticRegression().fit(*month(0, 3000, rng))
        row = []
        for m in range(1, 13):
            x, y = month(m, 3000, rng)
            new = LogisticRegression().fit(*month(m - 1, 3000, rng))
            row.append([old.score(x, y), new.score(x, y)])
        out.append(row)
    r = np.mean(out, 0) * 100
    print('frozen', r[:, 0].round(1)); print('retrained', r[:, 1].round(1))
    fig, ax = plt.subplots(figsize=(8, 3.9))
    x = np.arange(1, 13)
    ax.plot(x, r[:, 1], color=SAGE, lw=2.4, marker='o', ms=4)
    ax.plot(x, r[:, 0], color=ROSE, lw=2.4, marker='o', ms=4)
    ax.text(12, r[-1, 1] + 1, 'retrained every month', color=SAGE_T, ha='right')
    ax.text(9, r[8, 0] - 4, 'trained once', color=ROSE_T, ha='right')
    ax.set(xlabel='months after launch', ylabel='accuracy, %', ylim=(50, 90), xticks=x)
    save(fig, '18m-drift', 'Accuracy as the rule behind the labels changes')


if __name__ == '__main__':
    bootstrap()
    groups()
    ab()
    drift()
