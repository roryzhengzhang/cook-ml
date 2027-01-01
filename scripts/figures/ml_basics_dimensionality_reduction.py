"""Figures for Machine Learning Fundamentals, chapter 10 (Dimensionality Reduction).

Run from the repo root:  python3 scripts/figures/ml_basics_dimensionality_reduction.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline

from ml_basics_style import CYAN, CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save

DIGITS = load_digits()
TEN = ['#8c5c98', '#eb959f', '#3e8250', '#48cae4', '#5b6b82', '#d9a441', '#35237a', '#b4505e', '#8fbf7f', '#0077b6']


def curse():
    for d in (1, 2, 3, 10, 100):
        print(f'side holding 1% of a cube, d={d}: {0.01 ** (1 / d):.3f}')
    rng = np.random.default_rng(0)
    dist = {}
    for d in (2, 10, 100, 1000):
        points, queries = rng.random((1000, d)), rng.random((200, d))
        D = np.array([np.sqrt(((points - q) ** 2).sum(1)) for q in queries])
        dist[d] = (D / D.mean(1, keepdims=True)).ravel()
        print(f'd={d}: nearest/average {(D.min(1) / D.mean(1)).mean():.3f}, farthest/average {(D.max(1) / D.mean(1)).mean():.3f}')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    d = np.arange(1, 51)
    axs[0].plot(d, 0.01 ** (1 / d), color=PLUM, lw=2.2)
    for k, off in ((2, (9, -6)), (10, (9, -11))):
        axs[0].scatter([k], [0.01 ** (1 / k)], color=PLUM, s=40, zorder=3)
        axs[0].annotate(f'{k} features: {0.01 ** (1 / k):.2f}', (k, 0.01 ** (1 / k)), xytext=off,
                        textcoords='offset points')
    axs[0].set(title='Box that holds 1% of the data', xlabel='number of features', ylabel='side length of the box', ylim=(0, 1))
    for d, c, tc, xy in ((2, GREY, MUTED, (.28, 1.0)), (10, ROSE, ROSE_T, (.56, 2.35)), (100, PLUM, PLUM, (.75, 5.8))):
        axs[1].hist(dist[d], bins=np.linspace(0, 2.4, 121), density=True, histtype='stepfilled', color=c, alpha=.6)
        axs[1].text(*xy, f'{d} features', color=tc, ha='center' if d == 2 else 'right')
    axs[1].set(title='Distances from new points to the data', xlabel='distance, divided by the average distance',
               yticks=[], ylabel='share of points', xlim=(0, 2.2))
    save(fig, '18j-curse-of-dimensionality', 'Space and distance with more features')


def people(n=80):
    rng = np.random.default_rng(4)
    h = rng.normal(170, 8, n)
    return np.column_stack([h, h + rng.normal(0, 3.5, n)])


def pca_two_features():
    X = np.array([[166, 168], [168, 166], [170, 170], [172, 174], [174, 172]], float)
    C = X - X.mean(0)
    print('five people: covariance', np.cov(C.T).tolist(), 'eigen', np.linalg.eigh(np.cov(C.T)))
    for v in ([1, 0], [1, 1], [1, -1]):
        u = np.array(v) / np.linalg.norm(v)
        print('  direction', v, 'scores', (C @ u).round(2), 'variance', (C @ u).var(ddof=1).round(2))
    u = np.ones(2) / 2 ** .5
    print('  rebuilt', (X.mean(0) + np.outer(C @ u, u)).tolist())
    m = C * [1, .01]
    val, vec = np.linalg.eigh(np.cov(m.T))
    print('  arm span in meters: direction', vec[:, 1].round(3), 'share', (val[1] / val.sum()).round(5))

    X = people()
    C = X - X.mean(0)
    val, vec = np.linalg.eigh(np.cov(C.T))
    v = vec[:, 1] * np.sign(vec[0, 1])
    print('80 people: direction', v.round(3), 'variances', val[::-1].round(1), 'share', (val[1] / val.sum()).round(3))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7))
    ax = axs[0]
    P = X.mean(0) + np.outer(C @ v, v)
    for a, b in zip(X, P):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=GREY, lw=.8, zorder=1)
    ends = X.mean(0) + np.outer([-27, 30], v)
    ax.plot(*ends.T, color=INK, lw=1.4, zorder=1)
    ax.scatter(*X.T, color=PLUM, s=24, zorder=3)
    ax.scatter(*P.T, color=CYAN, s=11, zorder=2)
    ax.text(151, 187, 'person', color=PLUM)
    ax.text(151, 184, 'position on the line', color=CYAN_T)
    ax.set_aspect('equal')
    ax.set(title='People and the first direction', xlabel='height, cm', ylabel='arm span, cm')
    ang = np.linspace(0, 180, 361)
    U = np.column_stack([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    var = (C @ U.T).var(0, ddof=1)
    axs[1].plot(ang, var, color=PLUM, lw=2.2)
    for i, name, dy in ((var.argmax(), 'most variation', 8), (var.argmin(), 'least variation', -17)):
        axs[1].scatter(ang[i], var[i], color=PLUM, s=40, zorder=3)
        axs[1].annotate(f'{name}, {ang[i]:.0f}°', (ang[i], var[i]), xytext=(0, dy), textcoords='offset points', ha='center')
    axs[1].set(title='Variance along each direction', xlabel='angle of the line, degrees', ylabel='variance of the positions',
               xticks=[0, 45, 90, 135, 180], ylim=(-15, var.max() * 1.15))
    save(fig, '18j-direction-of-most-variation', 'Direction of most variation')


def digits():
    X = DIGITS.data
    p = PCA().fit(X)
    cum = p.explained_variance_ratio_.cumsum()
    print('digits', X.shape, 'total variance', p.explained_variance_.sum().round(1))
    for k in (1, 2, 5, 10, 20, 30, 40, 64):
        R = X.mean(0) + (X - X.mean(0)) @ p.components_[:k].T @ p.components_[:k]
        print(f'  {k}: share {cum[k-1]:.3f}, rms pixel error {np.sqrt(((X - R) ** 2).mean()):.2f}, lost/total {((X - R) ** 2).sum() / ((X - X.mean(0)) ** 2).sum():.3f}')
    print('  first share', p.explained_variance_ratio_[:3].round(3), 'for 90%, 95%', (cum < .9).sum() + 1, (cum < .95).sum() + 1)
    print('  constant pixels', (X.std(0) == 0).sum())
    ks = [0, 2, 10, 20, 30, 64]
    names = ['mean image', '2', '10', '20', '30', 'all 64']
    rows = [3, 24, 8]
    fig, axs = plt.subplots(3, 6, figsize=(11, 6))
    for r, i in enumerate(rows):
        print('  row', r, 'label', DIGITS.target[i])
        for c, k in enumerate(ks):
            V = p.components_[:k]
            img = X.mean(0) + (X[i] - X.mean(0)) @ V.T @ V
            axs[r, c].imshow(img.reshape(8, 8), cmap='gray_r', vmin=0, vmax=16)
            axs[r, c].set(xticks=[], yticks=[])
            for s in axs[r, c].spines.values():
                s.set(visible=True, color='#dddddd')
            if r == 0:
                axs[r, c].set_title(names[c] if k in (0, 64) else f'{k} components', fontsize=11)
    save(fig, '18j-rebuilt-digits', 'Handwritten digits rebuilt from a few components')


def before_a_model():
    Xtr, Xte, ytr, yte = train_test_split(DIGITS.data, DIGITS.target, test_size=.25, random_state=0, stratify=DIGITS.target)
    print('split', len(Xtr), len(Xte))
    for k in (2, 5, 10, 20, 30, 64):
        a = make_pipeline(PCA(k), KNeighborsClassifier(5)).fit(Xtr, ytr).score(Xte, yte)
        b = make_pipeline(PCA(k), LogisticRegression(max_iter=10000)).fit(Xtr, ytr).score(Xte, yte)
        print(f'  PCA {k}: 5-NN {a:.3f}, logistic {b:.3f}')
    print('  raw 5-NN', KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte))
    pipe = make_pipeline(PCA(), KNeighborsClassifier(5))
    gs = GridSearchCV(pipe, {'pca__n_components': [2, 5, 10, 20, 30, 64]}, cv=5).fit(Xtr, ytr)
    print('  cv', dict(zip([2, 5, 10, 20, 30, 64], gs.cv_results_['mean_test_score'].round(3))))

    # Made-up people: swimmers have a longer reach for their height.
    rng = np.random.default_rng(1)
    n = 200
    h = rng.normal(172, 8, 2 * n)
    y = np.repeat([0, 1], n)
    X = np.column_stack([h, h + 9 * y + rng.normal(0, 2, 2 * n)])
    tr = rng.permutation(2 * n)
    tr, te = tr[:300], tr[300:]
    p = PCA().fit(X[tr])
    print('swimmers: share', p.explained_variance_ratio_.round(3), 'directions', p.components_.round(2).tolist())
    Z = p.transform(X)
    for name, F in (('both', X), ('PC1', Z[:, :1]), ('PC2', Z[:, 1:])):
        print('  ', name, LogisticRegression(max_iter=5000).fit(F[tr], y[tr]).score(F[te], y[te]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), gridspec_kw={'width_ratios': [1, 1.25]})
    for c, tc, m, k, name, at in ((GREY, MUTED, 'o', 0, 'everyone else', (181, 161)), (PLUM, PLUM, '^', 1, 'swimmers', (152, 188))):
        axs[0].scatter(*X[y == k].T, color=c, marker=m, s=17)
        axs[0].text(*at, name, color=tc)
    v = p.components_[0] * np.sign(p.components_[0, 0])
    axs[0].plot(*(X.mean(0) + np.outer([-32, 32], v)).T, color=INK, lw=1.4)
    axs[0].set_aspect('equal')
    axs[0].set(title='Both features', xlabel='height, cm', ylabel='arm span, cm')
    s = np.sign(p.components_[0, 0])
    b = np.linspace(-36, 36, 31)
    axs[1].hist([s * Z[y == 0, 0]], bins=b, color=GREY, alpha=.6)
    axs[1].hist([s * Z[y == 1, 0]], bins=b, color=PLUM, alpha=.5)
    axs[1].set_ylim(0, 31)
    axs[1].text(-34, 26, 'everyone else', color=MUTED)
    axs[1].text(18, 26, 'swimmers', color=PLUM)
    axs[1].set(title='First component only', xlabel='position along the line, cm', ylabel='people')
    save(fig, '18j-discarded-label-information', 'Groups that the first component mixes together')


def same_neighbor(Z, y):
    i = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)[1]
    near = np.where(i[:, 0] == np.arange(len(Z)), i[:, 1], i[:, 0])
    return (y[near] == y).mean()


def maps():
    X, y = DIGITS.data, DIGITS.target
    P = PCA(2).fit_transform(X)
    T = TSNE(2, perplexity=30, init='pca', random_state=0).fit_transform(X)
    print('nearest neighbor shares digit: pixels', same_neighbor(X, y).round(3), 'PCA', same_neighbor(P, y).round(3), 't-SNE', same_neighbor(T, y).round(3))
    # Made-up groups in ten dimensions: one tight, one wide, one far away.
    rng = np.random.default_rng(0)
    c = np.zeros((3, 10))
    c[1, 0], c[2, 0] = 15, 90
    sd = [1, 4, 1]
    B = np.vstack([rng.normal(c[i], sd[i], (150, 10)) for i in range(3)])
    g = np.repeat([0, 1, 2], 150)
    PB = PCA(2).fit_transform(B)
    PB *= np.sign(PB[g == 2, 0].mean())
    TB = TSNE(2, perplexity=30, init='pca', random_state=0).fit_transform(B)
    for name, M in (('PCA', PB), ('t-SNE', TB)):
        m = np.array([M[g == i].mean(0) for i in range(3)])
        r = [np.sqrt(((M[g == i] - m[i]) ** 2).sum(1).mean()) for i in range(3)]
        print(name, 'spread', np.round(r, 1), 'wide/tight', round(r[1] / r[0], 2),
              'gaps 01, 12', np.linalg.norm(m[0] - m[1]).round(1), np.linalg.norm(m[1] - m[2]).round(1),
              'ratio', (np.linalg.norm(m[1] - m[2]) / np.linalg.norm(m[0] - m[1])).round(2))
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.6))
    for ax, M, t in ((axs[0, 0], P, 'Digits, PCA'), (axs[0, 1], T, 'Digits, t-SNE')):
        for k in range(10):
            ax.scatter(*M[y == k].T, s=7, color=TEN[k], alpha=.65, lw=0)
        for k in range(10):
            ax.text(*np.median(M[y == k], 0), str(k), fontsize=14, weight='bold', color=INK, ha='center', va='center',
                    bbox=dict(boxstyle='circle,pad=.15', fc='white', ec=TEN[k], alpha=.9))
        ax.set_title(t)
    for ax, M, t in ((axs[1, 0], PB, 'Three made-up groups, PCA'), (axs[1, 1], TB, 'Three made-up groups, t-SNE')):
        for i, (col, tc, name) in enumerate(((PLUM, PLUM, 'tight'), (ROSE, ROSE_T, 'wide'), (SAGE, SAGE_T, 'far'))):
            ax.scatter(*M[g == i].T, s=11, color=col, alpha=.7, lw=0)
            ax.text(M[g == i, 0].mean(), M[g == i, 1].max() + np.ptp(M[:, 1]) * .03, name, color=tc, ha='center', fontsize=12)
        ax.set_title(t)
    for ax in axs[1]:
        ax.margins(.09)
        ax.set_aspect('equal', adjustable='datalim')
    for ax in axs.ravel():
        ax.set(xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set(visible=True, color='#cccccc')
    save(fig, '18j-pca-and-t-sne-maps', 'PCA and t-SNE maps')


def ratings():
    # Made-up ratings. nan marks a movie the person has not rated.
    R = np.array([[5, 4, 1, np.nan], [4, 5, np.nan, 2], [1, np.nan, 5, 4], [2, 1, 4, 5]], float)
    seen = ~np.isnan(R)
    mu = R[seen].mean()
    rng = np.random.default_rng(0)
    U, V = rng.normal(0, .1, (4, 1)), rng.normal(0, .1, (4, 1))
    lam = .1
    for _ in range(200):
        for i in range(4):
            A = V[seen[i]]
            U[i] = np.linalg.solve(A.T @ A + lam * np.eye(1), A.T @ (R[i, seen[i]] - mu))
        for j in range(4):
            A = U[seen[:, j]]
            V[j] = np.linalg.solve(A.T @ A + lam * np.eye(1), A.T @ (R[seen[:, j], j] - mu))
    print('ratings mean', round(mu, 3), 'people', U.ravel().round(2), 'movies', V.ravel().round(2))
    print((mu + U @ V.T).round(2))


if __name__ == '__main__':
    curse()
    pca_two_features()
    digits()
    before_a_model()
    maps()
    ratings()
