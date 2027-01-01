"""Figures for Machine Learning Fundamentals, chapter 8 (Trees and Ensembles).

Run from the repo root:  python3 scripts/figures/ml_basics_trees_and_ensembles.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.datasets import load_digits
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from ml_basics_style import GREY, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, plt, save

TINT = ListedColormap(['#dcebdf', '#fbe3e6'])      # repaid, defaulted


def loans(n, rng):
    """Made-up loans. Income in thousands, debt payments as a percent of income, 1 = defaulted."""
    income, debt = rng.uniform(20, 120, n), rng.uniform(0, 60, n)
    risky = np.where(debt > 35, income < 80, income < 40)
    return np.c_[income, debt], (rng.random(n) < np.where(risky, .85, .10)).astype(int)


def gini(y):
    p = np.bincount(y) / len(y)
    return 1 - (p ** 2).sum()


def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def draw_regions(ax, tree, X, y, size=11):
    gx, gy = np.meshgrid(np.linspace(20, 120, 800), np.linspace(0, 60, 800))
    ax.pcolormesh(gx, gy, tree.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape), cmap=TINT, vmin=0, vmax=1,
                  rasterized=True)
    ax.scatter(*X[y == 0].T, s=size, color=SAGE, label='repaid')
    ax.scatter(*X[y == 1].T, s=size + 5, color=ROSE_T, marker='^', label='defaulted')
    ax.set(xlim=(20, 120), ylim=(0, 60), xlabel='income, thousands of dollars', ylabel='debt payments, % of income')


def loan_tree():
    X, y = loans(300, np.random.default_rng(0))
    m = DecisionTreeClassifier(random_state=0, ccp_alpha=.00586).fit(X, y)      # the pruned tree found in depth()
    t = m.tree_
    print('LOAN TREE  train accuracy', m.score(X, y))
    for i in range(t.node_count):
        print('  node', i, 'feature', t.feature[i], 'threshold', round(t.threshold[i], 2), 'n', t.n_node_samples[i],
              'default share', t.value[i][0][1].round(3), 'children', t.children_left[i], t.children_right[i])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'width_ratios': [1.15, 1]})
    ax = axs[0]
    ax.set(xlim=(0, 10), ylim=(-.5, 7.2))
    ax.axis('off')

    def box(x, yy, text, fc, ec):
        ax.text(x, yy, text, ha='center', va='center', fontsize=10, bbox=dict(boxstyle='round,pad=.5', fc=fc, ec=ec))

    L, R = t.children_left, t.children_right
    low = L[0]
    mid = R[low]
    pos = {0: (6.2, 6.6), R[0]: (8.7, 4.5), low: (3.9, 4.5), L[low]: (1.3, 2.4), mid: (6.0, 2.4),
           L[mid]: (4.4, .3), R[mid]: (7.6, .3)}
    for i in pos:
        if L[i] >= 0:
            for c, word in ((L[i], 'yes'), (R[i], 'no')):
                ax.plot([pos[i][0], pos[c][0]], [pos[i][1], pos[c][1]], color=GREY, lw=1.3, zorder=0)
                mx, my = (pos[i][0] + pos[c][0]) / 2, (pos[i][1] + pos[c][1]) / 2
                ax.text(mx, my, word, ha='center', va='center', fontsize=9, color=MUTED,
                        bbox=dict(fc='white', ec='none', pad=1.5))
    for i, (x, yy) in pos.items():
        if L[i] >= 0:
            q = f'Debt ≤ {t.threshold[i]:.1f}%?' if t.feature[i] else f'Income ≤ ${t.threshold[i]:.1f}k?'
            box(x, yy, q, 'white', GREY)
        else:
            share, n = t.value[i][0][1], t.n_node_samples[i]
            bad = share > .5
            box(x, yy, f'{"default" if bad else "repay"}\n{round(share * n)} of {n} defaulted',
                '#fbe3e6' if bad else '#dcebdf', ROSE_T if bad else SAGE)
    draw_regions(axs[1], m, X, y, 13)
    axs[1].legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1), ncol=2, fontsize=9)
    save(fig, '18h-loan-tree', 'A decision tree for loans and its regions')


def split_numbers():
    income = np.array([22, 28, 31, 36, 44, 52, 58, 67, 80, 95])
    y = np.array([1, 1, 0, 1, 1, 0, 0, 1, 0, 0])
    print('SPLIT  parent gini', gini(y), 'entropy', entropy(y))
    for i in range(1, 10):
        a, b = y[:i], y[i:]
        print('  cut', (income[i - 1] + income[i]) / 2, 'gini', round((i * gini(a) + (10 - i) * gini(b)) / 10, 3),
              'entropy', round((i * entropy(a) + (10 - i) * entropy(b)) / 10, 3))
    # Two splits of 80 people with equally many mistakes.
    for parts in (((30, 10), (10, 30)), ((20, 40), (20, 0))):
        g = [1 - (p / (p + q)) ** 2 - (q / (p + q)) ** 2 for p, q in parts]
        n = [p + q for p, q in parts]
        print('  ', parts, 'mistakes', sum(min(p) for p in parts), 'gini', np.average(g, weights=n).round(3))
    r = np.array([1500, 1600, 2000, 2200.])
    print('  rents variance', r.var(), 'halves', r[:2].var(), r[2:].var(), 'weighted', (r[:2].var() + r[2:].var()) / 2)


def depth():
    X, y = loans(300, np.random.default_rng(0))
    X2, y2 = loans(300, np.random.default_rng(1))
    Xt, yt = loans(20000, np.random.default_rng(99))
    share = 25 / 60 * 60 / 100 + 35 / 60 * 20 / 100
    print('DEPTH  best possible error', share * .15 + (1 - share) * .10)
    ds, tr, te = list(range(1, 16)), [], []
    for d in ds:
        m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y)
        m2 = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X2, y2)
        tr.append(1 - m.score(X, y))
        te.append(1 - m.score(Xt, yt))
        print(f'  depth {d:2d} leaves {m.get_n_leaves():3d} train err {tr[-1]:.3f} test err {te[-1]:.3f}'
              f'  disagree with tree on other sample {(m.predict(Xt) != m2.predict(Xt)).mean():.3f}')
    full = DecisionTreeClassifier(random_state=0).fit(X, y)
    print('  full: depth', full.get_depth(), 'leaves', full.get_n_leaves(), 'test err', 1 - full.score(Xt, yt))
    path = full.cost_complexity_pruning_path(X, y)
    from sklearn.model_selection import cross_val_score
    alphas = np.clip(path.ccp_alphas, 0, None)
    cv = [cross_val_score(DecisionTreeClassifier(random_state=0, ccp_alpha=a), X, y, cv=5).mean() for a in alphas]
    a = alphas[int(np.argmax(cv))]
    pr = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(X, y)
    print('  pruned by 5-fold cv: alpha', a, 'leaves', pr.get_n_leaves(), 'test err', 1 - pr.score(Xt, yt))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    draw_regions(axs[0], full, X, y)
    axs[0].set_title(f'Fully grown tree, {full.get_n_leaves()} leaves', fontsize=11, pad=24)
    axs[0].legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, .985), ncol=2, fontsize=9)
    axs[1].plot(ds, tr, color=SAGE, marker='o', ms=4, lw=2)
    axs[1].plot(ds, te, color=PLUM, marker='o', ms=4, lw=2)
    axs[1].text(9.5, te[9] + .012, 'test error', color=PLUM)
    axs[1].text(9.5, tr[9] + .016, 'training error', color=SAGE_T)
    axs[1].set(xlabel='maximum depth', ylabel='share of wrong predictions', ylim=(-.01, None), xticks=[1, 3, 5, 7, 9, 11, 13, 15])
    axs[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axs[1].set_title('Error by depth', fontsize=11, pad=24)
    save(fig, '18h-tree-depth', 'Overfitting in a deep tree')


def forests():
    print('CORRELATION', [(B, .5 + .5 / B) for B in (1, 10, 100)], ' bootstrap left out', (1 - 1 / 1000) ** 1000)
    X, y = load_digits(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=.3, random_state=0, stratify=y)
    print('FORESTS digits', X.shape, len(Xa), len(Xb))
    one = [1 - DecisionTreeClassifier(random_state=s).fit(Xa, ya).score(Xb, yb) for s in range(10)]
    print('  single tree test error, mean of 10 seeds', np.mean(one))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    Bs = np.arange(1, 301)
    for name, mf, c, tc, dy in (('bagging, all 64 features', None, GREY, MUTED, .012),
                                ('random forest, 8 features per split', 'sqrt', PLUM, PLUM, -.018)):
        curves, trees_err, rho, oob = [], [], [], []
        for s in range(5):
            f = RandomForestClassifier(300, max_features=mf, random_state=s, oob_score=True, n_jobs=-1).fit(Xa, ya)
            P = np.stack([t.predict_proba(Xb) for t in f.estimators_])
            curves.append([(P[:B].mean(0).argmax(1) != yb).mean() for B in Bs])
            wrong = P.argmax(2) != yb
            trees_err.append(wrong.mean())
            C = np.corrcoef(wrong[:100].astype(float))
            rho.append(C[np.triu_indices(100, 1)].mean())
            oob.append(1 - f.oob_score_)
        m = np.mean(curves, 0)
        print(f'  {name}: avg tree err {np.mean(trees_err):.3f}  corr of mistakes {np.mean(rho):.3f}'
              f'  ensemble err 10 {m[9]:.3f} 100 {m[99]:.3f} 300 {m[-1]:.3f}  oob {np.mean(oob):.3f}')
        ax.plot(Bs, m, color=c, lw=2.2)
        ax.text(300, m[-1] + dy, name, color=tc, ha='right')
    ax.axhline(np.mean(one), color=ROSE, lw=1.6, ls='--')
    ax.text(300, np.mean(one) + .006, 'one tree on all the training data', color=ROSE_T, ha='right')
    ax.set(xlabel='number of trees', ylabel='test error', ylim=(0, .26), xlim=(0, 302))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(fig, '18h-forest-error', 'Test error on handwritten digits')


def best_stump(x, r):
    best = None
    s = np.sort(x)
    for cut in (s[:-1] + s[1:]) / 2:
        left = x <= cut
        a, b = r[left].mean(), r[~left].mean()
        err = ((r - np.where(left, a, b)) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, cut, a, b)
    return best[1:]


def boosting_practice():
    x, y = np.array([900, 1100, 1500, 2400.]), np.array([200, 220, 300, 480.])
    pred = np.full(4, y.mean())
    print('BOOSTING  start', pred, 'rmse', np.sqrt(((y - pred) ** 2).mean()))
    for _ in range(2):
        r = y - pred
        cut, a, b = best_stump(x, r)
        pred = pred + .5 * np.where(x <= cut, a, b)
        print('  residuals', r, 'cut', cut, 'leaves', a, b, 'pred', pred, 'rmse', np.sqrt(((y - pred) ** 2).mean()).round(1))
    g = GradientBoostingRegressor(n_estimators=2, max_depth=1, learning_rate=.5).fit(x[:, None], y)
    print('  sklearn', g.predict(x[:, None]))


def boosting_rounds():
    rng = np.random.default_rng(4)
    x = np.sort(rng.uniform(0, 24, 120))
    f = lambda h: 30 + 25 * np.exp(-((h - 8.5) / 1.6) ** 2) + 32 * np.exp(-((h - 17.5) / 2.1) ** 2) - 18 * (h < 5)
    y = f(x) + rng.normal(0, 4, 120)
    g = np.linspace(0, 24, 1000)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, B in zip(axs, (1, 10, 100)):
        m = GradientBoostingRegressor(n_estimators=B, max_depth=1, learning_rate=.3).fit(x[:, None], y)
        print('ROUNDS', B, 'train rmse', np.sqrt(((y - m.predict(x[:, None])) ** 2).mean()).round(1))
        ax.scatter(x, y, s=12, color=GREY)
        ax.plot(g, m.predict(g[:, None]), color=PLUM, lw=2.1)
        ax.set(xlabel='hour of the day', xticks=[0, 6, 12, 18, 24])
        ax.set_title('1 tree' if B == 1 else f'{B} trees', fontsize=11)
    axs[0].set_ylabel('trip time, minutes')
    save(fig, '18h-boosting-rounds', 'Boosted predictions after 1, 10 and 100 trees')


def houses(n, rng):
    """Made-up house prices in thousands of dollars."""
    size, age, dist, garage = rng.uniform(700, 3000, n), rng.uniform(0, 80, n), rng.uniform(0, 30, n), rng.integers(0, 2, n)
    p = 60 + .14 * size - 1.0 * np.minimum(age, 40) + 90 * np.exp(-dist / 6) * (size / 1500) + 25 * garage * (dist > 8)
    return np.c_[size, age, dist, garage], p + rng.normal(0, 30, n)


def controls():
    rng = np.random.default_rng(0)
    (Xa, ya), (Xv, yv), (Xt, yt) = houses(500, rng), houses(500, rng), houses(5000, rng)
    rm = lambda a, b: np.sqrt(((a - b) ** 2).mean())
    print('CONTROLS')
    for lr in (1.0, .1, .01):
        m = GradientBoostingRegressor(n_estimators=2000, learning_rate=lr, max_depth=3, random_state=0).fit(Xa, ya)
        v = np.array([rm(yv, p) for p in m.staged_predict(Xv)])
        b = v.argmin()
        print(f'  lr {lr}: best trees {b + 1} val {v[b]:.1f}, at 2000 trees train {rm(ya, m.predict(Xa)):.1f} val {v[-1]:.1f}'
              f' test {rm(yt, m.predict(Xt)):.1f}')


def importance():
    def table(n, rng):
        X, y = loans(n, rng)
        return np.c_[X, rng.permutation(n) + 1], y

    rng = np.random.default_rng(0)
    (Xa, ya), (Xt, yt) = table(300, rng), table(2000, rng)
    dup = lambda X, r: np.c_[X, X[:, 0] / 12 * r.normal(1, .02, len(X))]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    print('IMPORTANCE')
    names = ['income', 'debt payments', 'application\nnumber']
    f = RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(Xa, ya)
    pi = permutation_importance(f, Xt, yt, n_repeats=20, random_state=0, n_jobs=-1).importances_mean
    print('  test acc', f.score(Xt, yt), 'impurity', f.feature_importances_.round(3), 'permutation', pi.round(3))
    Da, Dt = dup(Xa, rng), dup(Xt, rng)
    f2 = RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(Da, ya)
    p2 = permutation_importance(f2, Dt, yt, n_repeats=20, random_state=0, n_jobs=-1).importances_mean
    print('  with monthly pay: test acc', f2.score(Dt, yt), 'impurity', f2.feature_importances_.round(3), 'permutation', p2.round(3))
    both = Dt.copy()
    drops = []
    for _ in range(20):
        o = rng.permutation(len(Dt))
        both[:, [0, 3]] = Dt[o][:, [0, 3]]
        drops.append(f2.score(Dt, yt) - f2.score(both, yt))
    print('  shuffle both pay columns together', np.mean(drops).round(3))
    for ax, v, c, title, xl in ((axs[0], f.feature_importances_, GREY, 'Impurity importance, training data', 'share of the total impurity drop'),
                                (axs[1], pi, PLUM, 'Permutation importance, test data', 'drop in accuracy, percentage points')):
        v = v * 100 if ax is axs[1] else v
        v = np.where(np.abs(v) < .05, 0, v)
        ax.barh(names[::-1], v[::-1], color=c, height=.6)
        for i, a in enumerate(v[::-1]):
            ax.text(max(a, 0) + v.max() * .02, i, f'{a:.2f}' if ax is axs[0] else f'{a:.1f}', va='center', fontsize=10)
        ax.set(xlabel=xl, xlim=(min(0, v.min() * 1.2), v.max() * 1.15))
        ax.set_title(title, fontsize=11)
    save(fig, '18h-feature-importance', 'Two importance scores for the same forest')


if __name__ == '__main__':
    loan_tree()
    split_numbers()
    depth()
    forests()
    boosting_practice()
    boosting_rounds()
    controls()
    importance()
