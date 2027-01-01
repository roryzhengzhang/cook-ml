"""Figures for Machine Learning Fundamentals, chapter 1 (Learning From Data).

Run from the repo root:  python3 scripts/figures/ml_basics_learning_from_data.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'public/images/machine-learning-basics'
PLUM, ROSE, SAGE, CYAN, GREY = '#8c5c98', '#eb959f', '#3e8250', '#48cae4', '#9aa0a6'
ROSE_T, SAGE_T, CYAN_T, INK, MUTED = '#b4505e', '#2f6b41', '#0077b6', '#333333', '#767676'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'})

# name, square feet, years old, monthly rent
FLATS = [('A', 740, 45, 1500), ('B', 760, 40, 1600), ('C', 700, 8, 2000),
         ('D', 810, 5, 2200), ('E', 500, 15, 1500), ('F', 1000, 25, 2400)]
NEW = np.array([750.0, 5.0])


def save(fig, name, title):
    fig.suptitle(title, fontsize=13.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)


def knn_predict(X_train, y_train, x_new, k):
    distances = np.sqrt(((X_train - x_new) ** 2).sum(axis=1))
    nearest = np.argsort(distances, kind='stable')[:k]
    return y_train[nearest].mean()


def types_of_learning():
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7))
    x = rng.uniform(450, 1050, 28)
    axs[0].scatter(x, 500 + 1.9 * x + rng.normal(0, 130, 28), color=PLUM, s=26)
    axs[0].plot([450, 1050], [1355, 2495], color=INK, lw=1.4)
    axs[0].set(title='Regression', xlabel='size, square feet', ylabel='monthly rent, dollars')
    a, b = rng.normal([2, 1.6], .75, (22, 2)), rng.normal([5, 4.4], .85, (22, 2))
    axs[1].scatter(*a.T, color=SAGE, s=26, label='not spam')
    axs[1].scatter(*b.T, color=ROSE, s=30, marker='^', label='spam')
    axs[1].plot([0.8, 6.4], [6.0, 0.1], color=INK, lw=1.4)
    axs[1].set(title='Classification', xlabel='links per 100 words', ylabel='exclamation marks per 100 words',
               xlim=(0, 7.2), ylim=(0, 7.6))
    axs[1].legend(frameon=False, fontsize=8.5, loc='upper left', ncol=2)
    for c in ([2, 6], [5.5, 5.5], [3.6, 2]):
        axs[2].scatter(*rng.normal(c, .6, (15, 2)).T, color=GREY, s=26)
    axs[2].set(title='Clustering', xlabel='visits per month', ylabel='average basket, tens of dollars',
               xlim=(0, 8), ylim=(0, 8))
    save(fig, '18a-types-of-learning', 'Three types of learning problem')


def neighbors():
    X = np.array([f[1:3] for f in FLATS], float)
    y = np.array([f[3] for f in FLATS], float)
    span = X.max(0) - X.min(0)
    raw = np.sqrt(((X - NEW) ** 2).sum(1))
    scaled = np.sqrt((((X - NEW) / span) ** 2).sum(1))
    size_only = np.abs(X[:, 0] - NEW[0])
    for label, d in (('size only', size_only), ('raw', raw), ('scaled', scaled)):
        near = np.argsort(d, kind='stable')[:3]
        print(label, dict(zip('ABCDEF', d.round(3))), [FLATS[i][0] for i in near], y[near].mean())
    print('function, scaled:', knn_predict(X / span, y, NEW / span, 3))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    raw_labels = {'A': ((-9, 5), 'right'), 'B': ((9, 5), 'left'), 'C': ((-9, 5), 'right'), 'D': ((9, -3), 'left')}
    for ax, d, S, title in ((axs[0], raw, np.ones(2), 'Raw units: mean rent $1,700'),
                            (axs[1], scaled, span, 'Scaled by range: mean rent $1,900')):
        near = set(np.argsort(d)[:3])
        P, q = X / S, NEW / S
        for i, f in enumerate(FLATS):
            hit = i in near
            if hit:
                ax.plot([q[0], P[i, 0]], [q[1], P[i, 1]], color=ROSE, lw=1.5, zorder=1)
            ax.scatter(*P[i], s=75, color=PLUM if hit else GREY, zorder=3)
            xy, ha = raw_labels.get(f[0], ((8, 7), 'left')) if ax is axs[0] else ((8, 7), 'left')
            ax.annotate(f'{f[0]}  ${f[3]:,}', P[i], xytext=xy, ha=ha, textcoords='offset points', fontsize=9)
        ax.scatter(*q, marker='*', s=230, color=CYAN, edgecolor=INK, lw=.7, zorder=4)
        ax.annotate('new', q, xytext=(-4, -17), textcoords='offset points', fontsize=9, color=CYAN_T)
        ax.set_title(title, fontsize=11)
        ax.set_aspect('equal')
    axs[0].set(xlabel='size, square feet', ylabel='age, years', xlim=(470, 1090), ylim=(-45, 115), yticks=[0, 50, 100])
    axs[1].set(xlabel='size, divided by its range of 500', ylabel='age, divided by its range of 40',
               xlim=(.9, 2.25), ylim=(-.12, 1.3))
    save(fig, '18a-neighbors-before-and-after-scaling', 'Nearest neighbors before and after scaling')


def baselines():
    t = np.array([20, 25, 60.])
    for name, g in (('mean', t.mean()), ('median', np.median(t))):
        print(name, g, 'MSE', ((t - g) ** 2).mean().round(1), 'MAE', np.abs(t - g).mean().round(1))
    g = np.linspace(12, 65, 500)
    mse = ((t[:, None] - g) ** 2).mean(0)
    mae = np.abs(t[:, None] - g).mean(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, v, best, c, tc, name in ((axs[0], mse, 35, PLUM, PLUM, 'squared error'),
                                     (axs[1], mae, 25, SAGE, SAGE_T, 'absolute error')):
        ax.plot(g, v, color=c, lw=2.2)
        low = np.interp(best, g, v)
        ax.scatter([best], [low], color=c, s=45, zorder=3)
        word = 'mean' if best == 35 else 'median'
        ax.annotate(f'{word}, {best} minutes', (best, low), xytext=(0, -17), textcoords='offset points',
                    ha='center', color=tc)
        ax.set(xlabel='the single number predicted, minutes', ylabel=f'mean {name}')
        ax.set_ylim(low - (v.max() - low) * .2, v.max())
        for k in t:
            ax.axvline(k, color=GREY, lw=.8, ls=':', zorder=0)
    save(fig, '18a-best-constant-predictions', 'Best constant prediction under two losses')


def train_and_test():
    # Simulated rents: a smooth curve in size plus noise from everything the size does not capture.
    rng = np.random.default_rng(0)
    size = rng.uniform(400, 1200, 200)
    rent = 900 + 1500 * (1 - np.exp(-(size - 300) / 450)) + rng.normal(0, 180, 200)
    Xtr, ytr, Xte, yte = size[:150, None], rent[:150], size[150:, None], rent[150:]
    ks = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150]
    err = lambda X, y, k: np.mean([abs(knn_predict(Xtr, ytr, x, k) - v) for x, v in zip(X, y)])
    tr, te = [err(Xtr, ytr, k) for k in ks], [err(Xte, yte, k) for k in ks]
    for k, a, b in zip(ks, tr, te):
        print(f'k={k:3d} train {a:6.1f} test {b:6.1f}')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    grid = np.linspace(400, 1200, 900)
    axs[0].scatter(Xtr[:, 0], ytr, color=GREY, s=13, alpha=.75)
    axs[0].plot(grid, [knn_predict(Xtr, ytr, np.array([g]), 1) for g in grid], color=ROSE, lw=1.1, label='1 neighbor')
    axs[0].plot(grid, [knn_predict(Xtr, ytr, np.array([g]), 12) for g in grid], color=PLUM, lw=2.3, label='12 neighbors')
    axs[0].set(xlabel='size, square feet', ylabel='monthly rent, dollars', title='Predictions')
    axs[0].legend(frameon=False, loc='lower right')
    axs[1].plot(ks, tr, color=SAGE, marker='o', ms=4, lw=2)
    axs[1].plot(ks, te, color=PLUM, marker='o', ms=4, lw=2)
    axs[1].set_xscale('log')
    axs[1].set_xticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100'])
    axs[1].minorticks_off()
    axs[1].text(1.35, tr[0] + 22, 'training error', color=SAGE_T)
    axs[1].text(1.35, te[0] + 6, 'test error', color=PLUM)
    axs[1].set(xlabel='number of neighbors', ylabel='mean absolute error, dollars', title='Error', ylim=(-8, None))
    save(fig, '18a-training-and-test-error', 'Training and test error for nearest neighbors')


if __name__ == '__main__':
    types_of_learning()
    neighbors()
    baselines()
    train_and_test()
