"""Figures for Machine Learning Fundamentals, chapter 3 (Generalization).

Run from the repo root:  python3 scripts/figures/ml_basics_generalization.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from ml_basics_style import GREY, INK, OUT, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save

np.seterr(all='ignore')   # Apple's BLAS raises false warnings in matmul
NOISE = 1.5
DEGREES = [1, 2, 4, 8, 12]
HOURS = np.arange(24) + .5   # one reading in the middle of each hour


def true_temp(h):
    """Made-up average temperature on a spring day, lowest at 4:00 and highest at 16:00."""
    return 15 - 5 * np.cos(2 * np.pi * (h - 4) / 24)


def readings(rng, per_hour=1):
    h = np.tile(HOURS, per_hour)
    return h, true_temp(h) + rng.normal(0, NOISE, len(h))


def powers(h, degree):
    return np.vander(h / 12 - 1, degree + 1, increasing=True)


def fit(h, y, degree):
    return np.linalg.lstsq(powers(h, degree), y, rcond=None)[0]


def rmse(h, y, w):
    return np.sqrt(np.mean((powers(h, len(w) - 1) @ w - y) ** 2))


def any_time(rng, n):
    h = rng.uniform(0, 24, n)
    return h, true_temp(h) + rng.normal(0, NOISE, n)


TEST = any_time(np.random.default_rng(1000), 1000)
ONE = readings(np.random.default_rng(0))           # the 24 readings used in the chapter


def polynomial_fits():
    h, y = ONE
    for d in DEGREES:
        w = fit(h, y, d)
        print(f'degree {d:2d} train {rmse(h, y, w):.2f} test {rmse(*TEST, w):.2f}')
    g = np.linspace(0, 24, 600)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, d in zip(axs, (1, 4, 12)):
        w = fit(h, y, d)
        ax.plot(g, true_temp(g), color=GREY, lw=1.5, ls='--', label='true average')
        ax.scatter(h, y, color=PLUM, s=24, zorder=3, label='readings')
        ax.plot(g, powers(g, d) @ w, color=ROSE, lw=2.2, label='fitted curve')
        ax.set(title='Degree 1, a line' if d == 1 else f'Degree {d}', xlabel='hour of the day', xticks=[0, 6, 12, 18, 24])
    axs[0].set_ylabel('temperature, °C')
    axs[0].legend(frameon=False, loc='upper left', fontsize=9)
    axs[0].set_ylim(6, 25)
    save(fig, '18c-polynomial-fits', 'Polynomial fits to 24 temperature readings')


def bias_and_variance():
    g = np.linspace(0, 24, 200)
    rng = np.random.default_rng(5)
    samples = [readings(rng) for _ in range(2000)]
    print('hourly noise variance', NOISE ** 2)
    for d in DEGREES:
        A = np.array([powers(g, d) @ fit(h, y, d) for h, y in samples])
        b, v = ((A.mean(0) - true_temp(g)) ** 2).mean(), A.var(0).mean()
        print(f'degree {d:2d} bias^2 {b:.2f} variance {v:.2f} total {b + v + NOISE**2:.2f}')
    g = np.linspace(0, 24, 400)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, d in zip(axs, (1, 4, 12)):
        for i, (h, y) in enumerate(samples[:25]):
            ax.plot(g, powers(g, d) @ fit(h, y, d), color=ROSE, lw=.9, alpha=.6, label='25 fits' if i == 0 else None)
        ax.plot(g, true_temp(g), color=INK, lw=2, ls='--', label='true average')
        ax.set(title=f'Degree {d}', xlabel='hour of the day', xticks=[0, 6, 12, 18, 24], ylim=(4, 27))
    axs[0].set_ylabel('temperature, °C')
    axs[0].legend(frameon=False, loc='upper left', fontsize=9)
    save(fig, '18c-refitted-curves', 'The same models refitted on 25 samples')


def learning_curves():
    days = np.array([1, 2, 3, 4, 6, 8, 12, 16, 20])
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    for ax, d in zip(axs, (1, 12)):
        tr, te = [], []
        for m in days:
            a = []
            for _ in range(300):
                h, y = readings(rng, m)
                w = fit(h, y, d)
                a.append([rmse(h, y, w), rmse(*TEST, w)])
            tr.append(np.mean(a, 0)[0]), te.append(np.mean(a, 0)[1])
        print('learning curve, degree', d, [(int(24 * m), round(a, 2), round(b, 2)) for m, a, b in zip(days, tr, te)])
        ax.plot(days * 24, te, color=PLUM, marker='o', ms=4, lw=2, label='test error')
        ax.plot(days * 24, tr, color=SAGE, marker='o', ms=4, lw=2, label='training error')
        ax.axhline(NOISE, color=GREY, ls=':', lw=1.3, label='noise in the readings')
        ax.set(title=f'Degree {d}', xlabel='number of training readings', ylim=(0, 4))
    axs[0].set_ylabel('root mean squared error, °C')
    axs[1].legend(frameon=False, loc='lower right')
    save(fig, '18c-learning-curves', 'Learning curves for a line and a degree-12 polynomial')


def lucky_winner():
    rng = np.random.default_rng(0)
    print('best of 20 coin flippers on 100 examples', (rng.binomial(100, .5, (100000, 20)).max(1)).mean().round(1))


def cross_validation():
    # 60 readings at random times, used only in the cross validation section. The chapter's table shows the plain averages.
    rng = np.random.default_rng(3)
    h = rng.uniform(0, 24, 60)
    y = true_temp(h) + rng.normal(0, NOISE, 60)
    folds = np.array_split(rng.permutation(60), 5)
    for d in (1, 2, 4, 6, 8, 10):
        e = [rmse(h[f], y[f], fit(np.delete(h, f), np.delete(y, f), d)) for f in folds]
        print(f'5-fold, degree {d:2d}', np.round(e, 2), 'average', np.mean(e).round(2),
              'test', rmse(*TEST, fit(h, y, d)).round(2))
    f = folds[1]   # the fold that ruins degree 10
    t = np.delete(h, f)
    early = h[f].min()
    print('degree 10, fold 2: training starts at hour', t.min().round(2), 'prediction at hour', early.round(2), 'is',
          (powers(np.array([early]), 10) @ fit(t, np.delete(y, f), 10)).round(1))
    wins, scores = [], []
    for _ in range(1000):
        i = rng.permutation(60)
        v, t = i[:12], i[12:]
        e = {d: rmse(h[v], y[v], fit(h[t], y[t], d)) for d in (1, 2, 4, 6, 8, 10)}
        wins.append(min(e, key=e.get)), scores.append(e[6])
    print('degree picked by one random split of 60:', {d: wins.count(d) for d in (1, 2, 4, 6, 8, 10)},
          'degree 6 score, 5th and 95th percentile', np.percentile(scores, [5, 95]).round(2))

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7))
    names = {0: 'not used', 1: 'training', 2: 'validation'}
    color = {0: '#e9ebee', 1: SAGE, 2: ROSE}
    kfold = 1 + np.eye(5, dtype=int).repeat(2, axis=1)
    patient = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 4])
    grouped = np.array([1 + (patient == f) for f in range(5)])
    timed = np.array([[1 if c < 2 * f + 2 else 2 if c < 2 * f + 4 else 0 for c in range(10)] for f in range(4)])
    for ax, M, title, xl in ((axs[0], kfold, 'Five folds', 'examples, shuffled'),
                             (axs[1], grouped, 'Grouped by patient', 'scans, labeled by patient'),
                             (axs[2], timed, 'Ordered by time', 'months, oldest first')):
        for r, row in enumerate(M):
            for c, v in enumerate(row):
                ax.add_patch(plt.Rectangle((c + .04, r + .1), .92, .8, color=color[v], lw=0))
        ax.set(xlim=(0, 10), ylim=(len(M), 0), title=title, xlabel=xl, yticks=np.arange(len(M)) + .5,
               yticklabels=[f'round {r + 1}' for r in range(len(M))])
        ax.set_xticks(np.arange(10) + .5, [''] * 10)
        if ax is axs[1]:
            ax.set_xticklabels(['ABCDE'[p] for p in patient])
        if ax is axs[2]:
            ax.set_xticklabels(range(1, 11))
        ax.tick_params(length=0)
        ax.spines[['left', 'bottom']].set_visible(False)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=color[v]) for v in (1, 2, 0)], [names[v] for v in (1, 2, 0)],
               loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.07))
    fig.suptitle('Three ways to form validation folds', fontsize=13.5, y=0.98)
    fig.tight_layout(rect=(0, .02, 1, .97))
    fig.savefig(OUT / '18c-validation-folds.png', dpi=200, bbox_inches='tight', pad_inches=.1)
    plt.close(fig)


def ridge_fit(X, y, lam):
    mean = X.mean(0)
    Xc = X - mean
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
    return w, y.mean() - mean @ w


def ridge():
    h, y = ONE
    X, T = powers(h, 12)[:, 1:], powers(TEST[0], 12)[:, 1:]
    m, s = X.mean(0), X.std(0)
    X, T = (X - m) / s, (T - m) / s
    print('degree 12, standardized, unpenalized weights', LinearRegression().fit(X, y).coef_.round())
    for lam in (0, 1e-4, .001, .01, .1, 1, 10, 100, 1000):
        if lam:
            w, b = ridge_fit(X, y, lam)
            r = Ridge(alpha=lam, solver='svd').fit(X, y)
            assert np.allclose(r.coef_, w, atol=1e-4)
        else:
            r = LinearRegression().fit(X, y)
            w, b = r.coef_, r.intercept_
        print(f'ridge lam {lam:<7} train {np.sqrt(np.mean((X @ w + b - y)**2)):.2f} '
              f'test {np.sqrt(np.mean((T @ w + b - TEST[1])**2)):.2f} largest |w| {abs(w).max():.1f}')


def penalties():
    for t in (3, .5):
        g = np.linspace(-1, 4, 500001)
        for lam in (2,):
            print('target', t, 'ridge', g[np.argmin((g - t)**2 + lam * g**2)].round(3),
                  'lasso', g[np.argmin((g - t)**2 + lam * abs(g))].round(3))
    g = np.linspace(-.7, 1.3, 801)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    err = (g - .5) ** 2
    for ax, pen, c, tc, name, best in ((axs[0], 2 * g**2, SAGE, SAGE_T, 'Ridge', 1 / 6),
                                       (axs[1], 2 * abs(g), ROSE, ROSE_T, 'Lasso', 0)):
        ax.plot(g, err, color=GREY, lw=1.6, label='squared error')
        ax.plot(g, pen, color=c, lw=1.6, ls='--', label='penalty')
        ax.plot(g, err + pen, color=PLUM, lw=2.4, label='sum of the two')
        low = np.interp(best, g, err + pen)
        ax.scatter([best], [low], color=PLUM, s=50, zorder=4)
        ax.annotate('lowest at ' + ('1/6' if best else '0'), (best, low), xytext=(.17, 1.0) if best else (.08, 1.5),
                    ha='center', color=PLUM, arrowprops=dict(arrowstyle='-', color=PLUM, lw=.8, shrinkB=5))
        ax.set(title=name, xlabel='weight', ylim=(-.05, 2.2))
    axs[0].set_ylabel('loss')
    axs[0].legend(frameon=False, loc='upper center')
    save(fig, '18c-ridge-and-lasso-on-one-weight', 'Ridge and lasso penalties on a weak weight')


def diabetes():
    D = load_diabetes(scaled=False)
    i = np.random.default_rng(0).permutation(442)
    a, b = i[:300], i[300:]
    sc = StandardScaler().fit(D.data[a])
    A, B, ya, yb = sc.transform(D.data[a]), sc.transform(D.data[b]), D.target[a], D.target[b]
    err = lambda m: np.sqrt(np.mean((m.predict(B) - yb) ** 2)).round(1)
    print('mean only', np.sqrt(np.mean((yb - ya.mean())**2)).round(1), D.feature_names)
    lcv = LassoCV(cv=5, alphas=np.logspace(-2, 2, 41)).fit(A, ya)
    print('lasso cv alpha', lcv.alpha_, err(lcv), lcv.coef_.round(1))
    # The chapter quotes 'lasso 5', a strong penalty picked by hand to show zeros.
    for name, m in (('ols', LinearRegression()), ('ridge 30', Ridge(30)), ('lasso 1', Lasso(1)), ('lasso 2', Lasso(2)), ('lasso 5', Lasso(5))):
        m.fit(A, ya)
        print(name, err(m), m.coef_.round(1), 'zeros', (m.coef_ == 0).sum())


def double_descent():
    sizes, E = [5, 10, 20, 30, 35, 40, 45, 50, 80, 200, 1000], []
    for s in range(200):
        r = np.random.default_rng(s)
        X, T = r.normal(size=(40, 10)), r.normal(size=(500, 10))
        beta = r.normal(size=10)
        beta /= np.linalg.norm(beta)
        y, yt = X @ beta + r.normal(0, .5, 40), T @ beta + r.normal(0, .5, 500)
        W = r.normal(size=(10, 1000))
        F, G = np.maximum(X @ W, 0), np.maximum(T @ W, 0)
        E.append([np.sqrt(np.mean((G[:, :p] @ np.linalg.lstsq(F[:, :p], y, rcond=None)[0] - yt)**2)) for p in sizes])
    print('double descent', dict(zip(sizes, np.median(E, 0).round(2))), 'zero guess', round(np.sqrt(1.25), 2))


def empty_fold():
    from math import comb
    print('20 of 100 patients, none of the 5 sick ones', round(comb(95, 20) / comb(100, 20), 3))


def leakage():
    wrong, right = [], []
    for s in range(50):
        r = np.random.default_rng(s)
        X, y = r.normal(size=(100, 2000)), r.permutation(np.repeat([0, 1], 50))
        top = lambda X, y: np.argsort(-abs(X[y == 1].mean(0) - X[y == 0].mean(0)))[:20]
        every = top(X, y)
        for t in np.array_split(r.permutation(100), 5):
            tr = np.setdiff1d(np.arange(100), t)
            for c, out in ((every, wrong), (top(X[tr], y[tr]), right)):
                out.append(KNeighborsClassifier(5).fit(X[tr][:, c], y[tr]).score(X[t][:, c], y[t]))
    print('columns picked on all rows', np.mean(wrong).round(3), 'inside each fold', np.mean(right).round(3))
    print('random search, 60 tries', 1 - .95**60)


if __name__ == '__main__':
    polynomial_fits()
    bias_and_variance()
    learning_curves()
    lucky_winner()
    cross_validation()
    ridge()
    penalties()
    diabetes()
    double_descent()
    empty_fold()
    leakage()
