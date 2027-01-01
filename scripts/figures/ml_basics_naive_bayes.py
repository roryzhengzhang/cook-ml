"""Figures for Machine Learning Fundamentals, chapter 6 (Naive Bayes).

Run from the repo root:  python3 scripts/figures/ml_basics_naive_bayes.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import warnings

import numpy as np
from matplotlib.lines import Line2D
from sklearn.datasets import load_digits, load_iris
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.naive_bayes import BernoulliNB, GaussianNB

from ml_basics_style import CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, plt, save

# NumPy on macOS raises false overflow warnings in matrix products. The results are finite.
warnings.filterwarnings('ignore', message='.*encountered in matmul')

IRIS = load_iris()
KEEP = IRIS.target > 0
X_IRIS, Y_IRIS = IRIS.data[KEEP], IRIS.target[KEEP] - 1     # 0 versicolor, 1 virginica
SEPAL, PETAL, WIDTH = 0, 2, 3
CV = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=0)


def normal(x, mean, sd):
    return np.exp(-(x - mean) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi))


def medical_test():
    sick, positive_sick, positive_healthy = 100, 90, round(9900 * .05)
    total = positive_sick + positive_healthy
    print(f'test: {positive_sick} + {positive_healthy} = {total}, posterior {positive_sick / total:.4f}')
    print(f'  prior 30%: {.3 * .9 / (.3 * .9 + .7 * .05):.4f}')
    print(f"  'free': {.3 * .4:.3f} v {.7 * .03:.3f} -> {.12 / (.12 + .021):.4f}")
    cols = 45
    i = np.arange(total)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    c, r = i // 13, i % 13
    hit = i < positive_sick
    ax.scatter(c[~hit], r[~hit], color=GREY, s=34, alpha=.65, lw=0)
    ax.scatter(c[hit], r[hit], color=PLUM, s=34, lw=0)
    ax.text(0 - .4, 13.2, '90 have the disease', color=PLUM, fontsize=11)
    ax.text(9, 13.2, '495 are healthy', color=MUTED, fontsize=11)
    ax.set(xlim=(-1, cols), ylim=(-1, 14.4))
    ax.axis('off')
    save(fig, '18f-positive-tests', 'The 585 positive tests among 10,000 people')


def petal_length():
    x = X_IRIS[:, PETAL]
    m = [x[Y_IRIS == c].mean() for c in (0, 1)]
    s = [x[Y_IRIS == c].std() for c in (0, 1)]
    sd = np.sqrt(np.mean(np.square(s)))
    d = [normal(5., mu, sd) for mu in m]
    print(f'petal means {np.round(m, 3)}, sds {np.round(s, 3)}, shared sd {sd:.3f}')
    print(f'  at 5.0 densities {np.round(d, 3)}, posterior {d[1] / sum(d):.4f}; midpoint {np.mean(m):.3f}')
    m2, sd2 = np.round(m, 2), round(sd, 2)
    d2 = [normal(5., mu, sd2) for mu in m2]
    print(f'  rounded inputs {m2} {sd2}: {np.round(d2, 3)}, {d2[1] / sum(d2):.4f}')
    slope = (m[1] - m[0]) / sd ** 2
    print(f'  log odds slope {slope:.3f}; boundary if versicolor 4x as common {np.mean(m) + np.log(4) / slope:.3f}'
          f', posterior at 5.0 {d[1] / (d[1] + 4 * d[0]):.4f}')
    g = np.linspace(2.6, 7.4, 400)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for c, color, text, name, pos in ((0, SAGE, SAGE_T, 'versicolor', 3.35), (1, ROSE, ROSE_T, 'virginica', 6.35)):
        axs[0].hist(x[Y_IRIS == c], bins=np.arange(2.95, 7.1, .25), density=True, color=color, alpha=.35)
        axs[0].plot(g, normal(g, m[c], sd), color=color, lw=2.2)
        axs[0].text(pos, .72, name, color=text, ha='center', fontsize=11)
    axs[0].set(xlabel='petal length, cm', ylabel='density', title='One curve per species')
    a, b = (normal(g, mu, sd) for mu in m)
    axs[1].plot(g, b / (a + b), color=PLUM, lw=2.4)
    axs[1].axhline(.5, color=GREY, lw=.9, ls=':')
    axs[1].axvline(np.mean(m), color=GREY, lw=.9, ls=':')
    axs[1].text(np.mean(m) + .1, .04, f'{np.mean(m):.2f} cm', color=MUTED)
    axs[1].set(xlabel='petal length, cm', ylabel='probability of virginica', title='Posterior from the two curves',
               ylim=(-.02, 1.02))
    save(fig, '18f-petal-length-curves', 'Two species described by petal length')


def log_gauss(P, mean, cov):
    diff = P - mean
    return -.5 * np.einsum('ij,jk,ik->i', diff, np.linalg.inv(cov), diff) - .5 * np.log(np.linalg.det(cov))


def gaussian_panel(ax, cols, kind, title, lims):
    X = X_IRIS[:, cols]
    means = [X[Y_IRIS == c].mean(0) for c in (0, 1)]
    covs = [np.cov(X[Y_IRIS == c].T, bias=True) for c in (0, 1)]
    if kind == 'shared':
        covs = [np.mean(covs, 0)] * 2
    if kind == 'naive':
        covs = [np.diag(np.diag(c)) for c in covs]
    gx, gy = np.meshgrid(np.linspace(*lims[0], 300), np.linspace(*lims[1], 300))
    P = np.c_[gx.ravel(), gy.ravel()]
    L = [log_gauss(P, m, c) for m, c in zip(means, covs)]
    for c, color, marker in ((0, SAGE, 'o'), (1, ROSE, '^')):
        ax.scatter(*X[Y_IRIS == c].T, color=color, marker=marker, s=26, alpha=.75, lw=0)
        peak = -.5 * np.log(np.linalg.det(covs[c]))
        # Ellipses that hold about 50% and 90% of each bell.
        ax.contour(gx, gy, (peak - L[c]).reshape(gx.shape), levels=[.693, 2.303], colors=[color], linewidths=1.5)
    ax.contour(gx, gy, (L[1] - L[0]).reshape(gx.shape), levels=[0], colors=[INK], linewidths=1.8)
    ax.set(title=title, xlim=lims[0], ylim=lims[1])


def species_legend(ax, **kw):
    ax.legend(handles=[Line2D([], [], color=SAGE, marker='o', ls='', label='versicolor'),
                       Line2D([], [], color=ROSE, marker='^', ls='', label='virginica'),
                       Line2D([], [], color=INK, lw=1.8, label='boundary')], frameon=False, fontsize=9, **kw)


def covariances():
    for c, name in ((0, 'versicolor'), (1, 'virginica')):
        R = np.corrcoef(X_IRIS[Y_IRIS == c].T)
        print(f'{name}: corr petal length/width {R[PETAL, WIDTH]:.2f}, sepal/petal length {R[SEPAL, PETAL]:.2f}')
    for cols, models in (([PETAL, WIDTH], (LinearDiscriminantAnalysis(), QuadraticDiscriminantAnalysis())),
                         ([SEPAL, PETAL], (QuadraticDiscriminantAnalysis(), GaussianNB()))):
        for M in models:
            print(f'  {cols} {type(M).__name__}: {cross_val_score(M, X_IRIS[:, cols], Y_IRIS, cv=CV).mean():.3f}')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    lims = ((2.6, 7.3), (.8, 2.75))
    gaussian_panel(axs[0], [PETAL, WIDTH], 'shared', 'Shared covariance', lims)
    gaussian_panel(axs[1], [PETAL, WIDTH], 'separate', 'Separate covariances', lims)
    for ax in axs:
        ax.set(xlabel='petal length, cm', ylabel='petal width, cm')
    species_legend(axs[0], loc='upper left')
    save(fig, '18f-shared-and-separate-covariances', 'Boundaries from shared and separate covariances')

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    lims = ((4.3, 8.4), (2.6, 7.4))
    gaussian_panel(axs[0], [SEPAL, PETAL], 'separate', 'Full covariances', lims)
    gaussian_panel(axs[1], [SEPAL, PETAL], 'naive', 'Naive Bayes', lims)
    for ax in axs:
        ax.set(xlabel='sepal length, cm', ylabel='petal length, cm')
    species_legend(axs[0], loc='upper left')
    save(fig, '18f-independence-on-iris', 'Two iris measurements with and without the independence assumption')


def spam_filter():
    spam, ham = np.array([3, 2, 1, 0, 0]), np.array([0, 0, 2, 2, 2])    # free prize now lunch meeting
    a, b = (spam + 1) / (spam.sum() + 5), (ham + 1) / (ham.sum() + 5)
    for name, idx in (('free lunch now', [0, 3, 2]), ('free prize now', [0, 1, 2])):
        s, h = .4 * a[idx].prod(), .6 * b[idx].prod()
        print(f'{name}: {s:.5f} v {h:.5f}, P(spam) {s / (s + h):.4f}')
    print('  log ratios', np.log(a / b).round(3))
    print('  (1e-4)**100 =', np.prod(np.full(100, 1e-4)), ' sum of logs', 100 * np.log(1e-4))
    print('  table of 20 yes/no words', 2 ** 20 - 1, ' covariance for 100 features', 100 * 101 // 2)
    for k in (1, 2, 3, 5):
        print(f'  evidence of 4x counted {k} times: {4 ** k / (4 ** k + 1):.4f}')


def threes_and_eights():
    D = load_digits()
    m = np.isin(D.target, [3, 8])
    return (D.data[m] > 7).astype(int), (D.target[m] == 8).astype(int)


def confidence():
    X, y = threes_and_eights()
    folds = StratifiedKFold(10, shuffle=True, random_state=0)
    R = np.corrcoef(X[y == 1].T + 1e-9 * np.random.default_rng(0).normal(size=(64, (y == 1).sum())))
    print('strongest pixel correlations within the eights', np.sort(np.abs(R[np.triu_indices(64, 1)]))[-5:].round(2))
    for name, M in (('naive Bayes', BernoulliNB()), ('logistic regression', LogisticRegression(max_iter=3000))):
        p = cross_val_predict(M, X, y, cv=folds, method='predict_proba')[:, 1]
        wrong, top = (p > .5) != y, np.maximum(p, 1 - p)
        sure = top > .99
        print(f'  {name}: accuracy {1 - wrong.mean():.3f} AUC {roc_auc_score(y, p):.3f} wrong {wrong.sum()} '
              f'over 99% sure {sure.sum()}, wrong {wrong[sure].sum()} ({wrong[sure].mean():.3%}), '
              f'expected wrong there {(1 - top[sure]).sum():.2f}, max confidence when wrong {top[wrong].max():.5f}, '
              f'median confidence {np.median(top):.5f}, when wrong {np.median(top[wrong]):.4f}')


def digit_errors():
    """Balanced training sets, so neither model is thrown off by a lopsided random draw."""
    X, y = threes_and_eights()
    models = {'naive Bayes': BernoulliNB(), 'logistic regression': LogisticRegression(max_iter=3000)}
    err = {k: {10: [], 200: []} for k in models}
    for r in range(300):
        rng = np.random.default_rng(r)
        groups = [rng.permutation(np.where(y == c)[0]) for c in (0, 1)]
        test = np.r_[groups[0][-60:], groups[1][-60:]]
        for n in (10, 200):
            train = np.r_[groups[0][:n // 2], groups[1][:n // 2]]
            for k, M in models.items():
                err[k][n].append((M.fit(X[train], y[train]).predict(X[test]) != y[test]).mean())
    print('3 v 8 test error', {k: {n: round(100 * np.mean(e), 1) for n, e in v.items()} for k, v in err.items()})


def made_up_emails(n, rng, phrases, p):
    """Yes/no words with class probabilities p[class]. With phrases, 40 of 100 words come in four groups of ten
    whose members mostly share one random draw, so they tend to appear together. Each word is as common as before."""
    y = rng.permutation(np.arange(n) % 2)
    u = rng.random((n, 100))
    if phrases:
        for g in range(4):
            k = slice(10 * g, 10 * g + 10)
            u[:, k] = np.where(rng.random((n, 10)) < .8, rng.random((n, 1)), u[:, k])
    return (u < p[y]).astype(int), y


def learning_curves(repeats=40, vocabulary=1):
    rng = np.random.default_rng(vocabulary)
    base, shift = rng.uniform(.05, .4, 100), rng.normal(0, .5, 100)
    center = np.log(base / (1 - base))
    p = np.array([1 / (1 + np.exp(-(center + s * shift / 2))) for s in (-1, 1)])
    sizes = [60, 120, 250, 500, 1000, 2000, 4000]
    models = {'naive Bayes': BernoulliNB(), 'almost no penalty': LogisticRegression(C=1e3, max_iter=3000),
              'tuned penalty': GridSearchCV(LogisticRegression(max_iter=3000), {'C': [.003, .01, .03, .1, .3, 1, 10]},
                                            scoring='neg_log_loss', cv=5)}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, phrases, title in zip(axs, (False, True), ('Words appear independently', 'Some words come in phrases')):
        err = {k: np.zeros((repeats, len(sizes))) for k in models}
        for r in range(repeats):
            rng = np.random.default_rng(1000 + r)
            X, y = made_up_emails(sizes[-1], rng, phrases, p)
            Xt, yt = made_up_emails(4000, rng, phrases, p)
            for j, n in enumerate(sizes):
                for k, M in models.items():
                    err[k][r, j] = (M.fit(X[:n], y[:n]).predict(Xt) != yt).mean()
        print(title)
        for (k, e), color, marker in zip(err.items(), (PLUM, GREY, SAGE), 'os^'):
            print(f'  {k:18s}', {n: round(float(100 * m), 1) for n, m in zip(sizes, e.mean(0))})
            label = k if k == 'naive Bayes' else f'logistic regression, {k}'
            ax.plot(sizes, 100 * e.mean(0), color=color, marker=marker, ms=5, lw=2.2, label=label)
        ax.set_xscale('log')
        ax.set_xticks([100, 300, 1000, 4000], ['100', '300', '1,000', '4,000'])
        ax.minorticks_off()
        ax.set_yticks([15, 20, 25, 30])
        ax.tick_params(labelleft=True)
        ax.set(xlabel='training emails', ylabel='test error, %', title=title)
    axs[0].legend(frameon=False, fontsize=9.5)
    save(fig, '18f-error-by-training-size', 'Test error on made-up emails')


if __name__ == '__main__':
    medical_test()
    petal_length()
    covariances()
    spam_filter()
    confidence()
    digit_errors()
    learning_curves()
