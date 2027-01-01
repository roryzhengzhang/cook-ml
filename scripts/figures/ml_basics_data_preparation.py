"""Figures for Machine Learning Fundamentals, chapter 7 (Data Preparation).

Run from the repo root:  python3 scripts/figures/ml_basics_data_preparation.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

from ml_basics_style import GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save

sigmoid = lambda z: 1 / (1 + np.exp(-z))


def missing():
    """Shop customers. Income in thousands. High earners skip the question more often."""
    def make(n, rng, accident=False):
        inc = rng.normal(60, 15, n).clip(15)
        visits = rng.poisson(6, n)
        spend = 2 * inc + 8 * visits + rng.normal(0, 15, n)
        gone = rng.random(n) < sigmoid((inc - 70) / 5)
        if accident:
            gone = rng.random(n) < .28
        return inc, visits, spend, gone
    rows = []
    for s in range(50):
        rng = np.random.default_rng(s)
        a, v, y, g = make(1000, rng)
        A, V, Y, G = make(5000, rng)
        m = a[~g].mean()
        f, F = np.where(g, m, a), np.where(G, m, A)
        err = lambda X, Z: np.sqrt(np.mean((LinearRegression().fit(X, y).predict(Z) - Y) ** 2))
        keep = LinearRegression().fit(np.c_[a, v][~g], y[~g]).predict(np.c_[F, V])
        rows.append([g.mean(), a.mean(), m, a.std(), f.std(), np.sqrt(np.mean((keep - Y) ** 2)), err(np.c_[f, v], np.c_[F, V]), err(np.c_[f, v, g], np.c_[F, V, G]), err(np.c_[a, v], np.c_[A, V]),
                     a[g].mean(), np.sqrt(np.mean((keep - Y)[G] ** 2))])
    print('missing share, true mean, observed mean, true sd, filled sd, RMSE drop rows then mean fill, mean fill, fill+flag, nothing missing, mean income of skippers, RMSE drop on missing rows\n ', np.mean(rows, 0).round(2))
    blind = []
    for s in range(50):
        rng = np.random.default_rng(s)
        a, v, y, g = make(1000, rng, True)
        A, V, Y, G = make(5000, rng, True)
        m = a[~g].mean()
        f, F = np.where(g, m, a), np.where(G, m, A)
        fits = [(np.c_[a, v][~g], y[~g], np.c_[F, V]), (np.c_[f, v], y, np.c_[F, V]), (np.c_[f, v, g], y, np.c_[F, V, G])]
        blind.append([np.sqrt(np.mean((LinearRegression().fit(p, q).predict(r) - Y) ** 2)) for p, q, r in fits])
    print('blanks by accident, RMSE drop rows, mean fill, fill+flag', np.mean(blind, 0).round(2))
    rng = np.random.default_rng(0)
    a, v, y, g = make(1000, rng)
    f = np.where(g, a[~g].mean(), a)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
    b = np.arange(15, 112, 4)
    axs[0].hist([a[~g], a[g]], b, stacked=True, color=[GREY, ROSE], label=['answered', 'skipped the question'])
    axs[0].set_ylim(0, 145)
    axs[0].legend(frameon=False, loc='upper left', fontsize=9)
    axs[1].hist(f, b, color=PLUM)
    axs[0].set(title='True incomes', xlabel='income, thousands', ylabel='customers')
    axs[1].set(title='After filling with the mean', xlabel='income, thousands')
    save(fig, '18l-mean-imputation', 'Incomes before and after filling the gaps')


def outliers():
    t = np.array([24, 26, 27, 29, 30, 31, 33, 35, 38, 400.])
    print('mean', t.mean(), 'median', np.median(t), 'sd', t.std(ddof=1).round(1), 'z of 400', ((400 - t.mean()) / t.std(ddof=1)).round(2), 'limit', round(9 / np.sqrt(10), 3))
    q1, q3 = np.percentile(t, [25, 75])
    print('quartiles', q1, q3, 'IQR', q3 - q1, 'fences', q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    print('without it: mean', t[:-1].mean().round(1), 'sd', t[:-1].std(ddof=1).round(1))


def skew():
    x = np.random.default_rng(0).lognormal(np.log(3000), 1.1, 5000)
    print('median', np.median(x).round(), 'mean', x.mean().round(), 'max', x.max().round(), 'share below a tenth of max', np.mean(x < x.max() / 10).round(3))
    print('IQR-rule outliers raw', np.mean(x > np.percentile(x, 75) + 1.5 * np.subtract(*np.percentile(x, [75, 25]))).round(3))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
    axs[0].hist(x / 1000, 60, color=ROSE)
    axs[1].hist(np.log10(x), 45, color=PLUM)
    axs[0].set(title='Followers, thousands', ylabel='accounts')
    axs[1].set(title='Same accounts, log scale', xticks=[2, 3, 4, 5], xticklabels=['100', '1,000', '10,000', '100,000'])
    save(fig, '18l-log-transform', 'A long-tailed feature and its logarithm')


def encode(c, y, C, k, m):
    """Target encoding with smoothing strength m, learned from (c, y) and applied to C."""
    s, n = np.bincount(c, y, k), np.bincount(c, minlength=k)
    return ((s + m * y.mean()) / np.maximum(n + m, 1e-9) if m else np.where(n > 0, s / np.maximum(n, 1), y.mean()))[C]


def target_encoding():
    k, n, rows = 500, 2000, []
    for s in range(50):
        rng = np.random.default_rng(s)
        c, C, y, Y = rng.integers(k, size=n), rng.integers(k, size=5000), rng.normal(size=n), rng.normal(size=5000)
        r = []
        for m in (0, 10):
            e, E = encode(c, y, c, k, m), encode(c, y, C, k, m)
            f = LinearRegression().fit(e[:, None], y)
            r += [f.score(e[:, None], y), f.score(E[:, None], Y)]
            o = np.zeros(n)
            for a, b in KFold(5, shuffle=True, random_state=s).split(c):
                o[b] = encode(c[a], y[a], c[b], k, m)
            f = LinearRegression().fit(o[:, None], y)
            r += [f.score(o[:, None], y), f.score(E[:, None], Y)]
        rows.append(r)
    print('pure noise codes, R2: m=0 naive train/test, out-of-fold train/test, then m=10\n ', np.mean(rows, 0).round(3))
    print('smoothing: 2 rows mean 3200, overall 2000, m=10', (2 * 3200 + 10 * 2000) / 12, '; 200 rows', (200 * 3200 + 10 * 2000) / 210)
    rng = np.random.default_rng(0)
    c, y = rng.integers(k, size=n), rng.normal(size=n)
    C, Y = rng.integers(k, size=n), rng.normal(size=n)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    line = np.polyfit(encode(c, y, c, k, 0), y, 1)  # learned once, drawn in both panels
    for ax, x, v, col, t in ((axs[0], encode(c, y, c, k, 0), y, ROSE, 'Rows used to compute the averages'), (axs[1], encode(c, y, C, k, 0), Y, PLUM, 'New rows')):
        ax.scatter(x, v, s=7, color=col, alpha=.5, lw=0)
        g = np.array([-2, 2])
        ax.plot(g, np.polyval(line, g), color=INK, lw=1.8)
        ax.set(title=t, xlabel='average label of the code')
    axs[0].set(ylabel='label', xlim=(-2.2, 2.2), ylim=(-3.5, 3.5))
    save(fig, '18l-target-encoding-leak', 'Target encoding on codes that mean nothing')


def imbalance():
    def make(n, rng):
        x = rng.normal(size=(n, 2))
        return x, (rng.random(n) < sigmoid(-5.2 + 1.5 * x[:, 0] + 1.0 * x[:, 1])).astype(int)
    rng = np.random.default_rng(0)
    (x, y), (X, Y) = make(20000, rng), make(100000, rng)
    w = (y == 0).sum() / (y == 1).sum()
    pos = np.flatnonzero(y)
    extra = rng.choice(pos, (y == 0).sum() - len(pos))
    o = np.r_[np.arange(len(y)), extra]
    u = np.r_[pos, rng.choice(np.flatnonzero(y == 0), len(pos), replace=False)]
    fit = lambda a, b, **kw: LogisticRegression(C=1e6, **kw).fit(a, b).predict_proba(X)[:, 1]
    P = {'plain': fit(x, y), 'weighted': fit(x, y, class_weight={0: 1, 1: w}), 'oversampled': fit(x[o], y[o]), 'undersampled': fit(x[u], y[u])}
    P['corrected'] = P['weighted'] / (P['weighted'] + w * (1 - P['weighted']))
    print('positive share train', y.mean().round(4), 'test', Y.mean().round(4), 'weight', round(w, 1), 'cutoff', round(1 / (1 + w), 4))
    for k, p in P.items():
        for t in ((.5, 1 / (1 + w)) if k == 'plain' else (.5,)):
            print(f'  {k:13s} cut {t:.3f} AUC {roc_auc_score(Y, p):.3f} mean p {p.mean():.3f} recall {recall_score(Y, p >= t):.3f} precision {precision_score(Y, p >= t, zero_division=0):.3f} flagged {(p >= t).mean():.3f}')
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for k, c, t, lab in (('plain', SAGE, SAGE_T, 'unweighted'), ('weighted', ROSE, ROSE_T, 'weighted')):
        p = P[k]
        q = np.quantile(p, np.linspace(0, 1, 13))
        i = np.digitize(p, q[1:-1])
        ax.plot([p[i == j].mean() for j in range(12)], [Y[i == j].mean() for j in range(12)], color=c, marker='o', ms=5, lw=2, label=lab)
    ax.plot([0, 1], [0, 1], color=GREY, ls=':', lw=1.2)
    ax.legend(frameon=False, loc='upper left')
    ax.set(xlabel='average predicted probability', ylabel='share that were positive', xlim=(0, 1), ylim=(0, 1))
    save(fig, '18l-class-weights-and-probabilities', 'Predicted probabilities with and without weights')


def duplicates():
    """Random labels. Copying rare rows before the folds are cut puts the same row on both sides."""
    a, b = [], []
    for s in range(20):
        rng = np.random.default_rng(s)
        x, y = rng.normal(size=(1000, 5)), (np.arange(1000) < 50).astype(int)
        o = np.r_[np.arange(1000), rng.choice(50, 900)]
        cv = KFold(5, shuffle=True, random_state=s)
        p = cross_val_predict(KNeighborsClassifier(1), x[o], y[o], cv=cv)
        a.append(recall_score(y[o], p))
        q = np.zeros(1000, int)
        for i, j in cv.split(x):
            r = i[y[i] == 1]
            t = np.r_[i, rng.choice(r, (y[i] == 0).sum() - len(r))]
            q[j] = KNeighborsClassifier(1).fit(x[t], y[t]).predict(x[j])
        b.append(recall_score(y, q))
    print('recall, copies made before the split', np.mean(a).round(3), 'after', np.mean(b).round(3))


if __name__ == '__main__':
    for f in (missing, outliers, skew, target_encoding, imbalance, duplicates):
        print(f'-- {f.__name__}')
        f()
