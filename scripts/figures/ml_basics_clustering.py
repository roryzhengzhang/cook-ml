"""Figures for Machine Learning Fundamentals, chapter 9 (Clustering).

Run from the repo root:  python3 scripts/figures/ml_basics_clustering.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.stats import norm
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

from ml_basics_style import CYAN, GREY, INK, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save

# Some BLAS builds raise spurious floating point warnings inside scikit-learn's matrix products.
warnings.filterwarnings('ignore', category=RuntimeWarning)

COLORS = np.array([PLUM, SAGE, ROSE, CYAN])
MARKERS = ['o', 's', '^', 'D']


def customers():
    """120 made-up customers of four kinds: visits per month and average spent per visit in dollars."""
    rng = np.random.default_rng(4)
    centers = [(10, 20), (4.5, 55), (1.8, 125), (9.5, 95)]
    spreads = [(1.2, 7), (1.1, 10), (.6, 13), (1.3, 11)]
    X = np.vstack([rng.normal(c, s, (30, 2)) for c, s in zip(centers, spreads)])
    return np.maximum(X, [.2, 3])


def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


def assign(X, centers):
    return ((X[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)


def objective(X, labels, centers):
    return ((X - centers[labels]) ** 2).sum()


def rounds(X, centers):
    """Every (labels, centers used for them) until the labels stop changing."""
    history = []
    while True:
        labels = assign(X, centers)
        history.append((labels, centers))
        if len(history) > 1 and np.array_equal(labels, history[-2][0]):
            return history
        centers = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centers[j]
                            for j in range(len(centers))])


def plus_plus(X, k, rng):
    """Plain k-means++, one candidate per center."""
    centers = [X[rng.integers(len(X))]]
    while len(centers) < k:
        d2 = ((X[:, None] - np.array(centers)) ** 2).sum(axis=2).min(axis=1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centers)


def six_numbers():
    x = np.array([1, 2, 3, 10, 11, 12.])[:, None]
    for i, (labels, c) in enumerate(rounds(x, np.array([[1.], [2.]])), 1):
        print('six numbers, round', i, labels, 'centers', c.ravel(), 'objective', round(objective(x, labels, c), 2))
    d2 = (x[:, 0] - 1) ** 2
    print('k-means++ after first center 1:', d2, d2.sum(), 'far group', d2[3:].sum() / d2.sum())
    a, b = np.mean([2, 1]), np.mean([7, 8, 9])
    print('silhouette of 3:', a, b, (b - a) / b, 'check', silhouette_samples(x, [0, 0, 0, 1, 1, 1])[2])


def scatter(ax, X, labels=None, centers=None):
    if labels is None:
        ax.scatter(*X.T, color=GREY, s=22)
    else:
        for j in np.unique(labels):
            ax.scatter(*X[labels == j].T, color=COLORS[j], marker=MARKERS[j], s=22, alpha=.8)
    if centers is not None:
        ax.scatter(*centers.T, marker='X', s=170, color=INK, edgecolor='white', lw=1.3, zorder=4)
    ax.set(xlabel='visits per month', xlim=(-.3, 14.5), ylim=(-3, 165))


def kmeans_on_customers():
    X = customers()
    Z = standardize(X)
    back = lambda c: c * X.std(axis=0) + X.mean(axis=0)
    runs, plus = [], []
    for seed in range(1000):
        rng = np.random.default_rng(seed)
        runs.append(rounds(Z, Z[rng.choice(len(Z), 4, replace=False)]))
        plus.append(rounds(Z, plus_plus(Z, 4, rng)))
    ends = np.array([objective(Z, *r[-1]) for r in runs])
    ends_plus = np.array([objective(Z, *r[-1]) for r in plus])
    best = min(ends.min(), ends_plus.min())
    print('best objective', best, 'share stuck: random', (ends > 1.5 * best).mean(), 'k-means++',
          (ends_plus > 1.5 * best).mean(), 'typical bad', np.median(ends[ends > 1.5 * best]))
    print('chance that ten random starts all fail', (ends > 1.5 * best).mean() ** 10)

    good = next(r for r, e in zip(runs, ends) if e < 1.01 * best and len(r) >= 5)
    print('good run rounds', len(good), [round(objective(Z, *h), 1) for h in good])
    print('final centers', back(good[-1][1]).round(1), np.bincount(good[-1][0]))
    fig, axs = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    scatter(axs[0], X, None, back(good[0][1]))
    scatter(axs[1], X, good[0][0], back(good[1][1]))
    scatter(axs[2], X, good[-1][0], back(good[-1][1]))
    for ax, t in zip(axs, ('Starting centers', 'After one round', f'After {len(good) - 1} rounds')):
        ax.set_title(t, fontsize=11)
    axs[0].set_ylabel('average spent per visit, dollars')
    save(fig, '18i-k-means-rounds', 'K-means on 120 customers')

    bad = min((r for r, e in zip(runs, ends) if e > 1.5 * best), key=lambda r: objective(Z, *r[-1]))
    print('bad run', [round(objective(Z, *h), 1) for h in bad], back(bad[-1][1]).round(1), np.bincount(bad[-1][0]))
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.1), sharey=True)
    for ax, r in zip(axs, (good, bad)):
        scatter(ax, X, r[-1][0], back(r[-1][1]))
        ax.set_title(f'Total squared distance {objective(Z, *r[-1]):.1f}', fontsize=11)
    axs[0].set_ylabel('average spent per visit, dollars')
    save(fig, '18i-two-starts', 'Two final results from different starts')


def stability(Z, k, repeats=100):
    """Cluster two random 80% subsets, label everyone with each set of centers, and compare."""
    rng = np.random.default_rng(0)
    scores = []
    for i in range(repeats):
        labels = []
        for _ in range(2):
            rows = rng.choice(len(Z), int(.8 * len(Z)), replace=False)
            labels.append(KMeans(k, n_init=10, random_state=i).fit(Z[rows]).predict(Z))
        scores.append(adjusted_rand_score(*labels))
    return np.mean(scores)


def number_of_clusters():
    Z = standardize(customers())
    ks = np.arange(1, 9)
    fits = [KMeans(k, n_init=20, random_state=0).fit(Z) for k in ks]
    sse = [f.inertia_ for f in fits]
    sil = [silhouette_score(Z, f.labels_) for f in fits[1:]]
    print('elbow', dict(zip(ks.tolist(), np.round(sse, 1))))
    print('silhouette', dict(zip(ks[1:].tolist(), np.round(sil, 2))))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    axs[0].plot(ks, sse, color=PLUM, marker='o', lw=2)
    axs[0].set(xlabel='number of clusters', ylabel='total squared distance', title='Elbow plot', ylim=(0, 255))
    axs[0].annotate('elbow at 4', (4, sse[3]), xytext=(4.5, 85), color=ROSE_T,
                    arrowprops=dict(arrowstyle='->', color=ROSE_T))
    axs[1].plot(ks[1:], sil, color=SAGE, marker='o', lw=2)
    axs[1].annotate('highest at 4', (4, sil[2]), xytext=(4.6, .74), color=SAGE_T, va='center')
    axs[1].set(xlabel='number of clusters', ylabel='average silhouette', title='Silhouette', ylim=(0, .8))
    save(fig, '18i-number-of-clusters', 'Two ways to choose the number of clusters')

    four = stability(Z, 4)
    print('stability, customers:', {k: round(stability(Z, k), 2) for k in (2, 3, 4, 5, 6)}, four)
    sil_noise, stab_noise = [], []
    for seed in range(20):
        U = standardize(np.random.default_rng(seed).uniform(size=(120, 2)))
        f = KMeans(4, n_init=20, random_state=0).fit(U)
        sil_noise.append(silhouette_score(U, f.labels_))
        stab_noise.append(stability(U, 4))
    print('uniform noise, k=4, 20 datasets: silhouette', np.mean(sil_noise), min(sil_noise), max(sil_noise),
          'stability', np.mean(stab_noise), min(stab_noise), max(stab_noise))


def mixture():
    for amount in (20, 32, 50):
        d = np.array([norm.pdf(amount, 20, 5), norm.pdf(amount, 50, 10)])
        print('basket', amount, 'densities', d.round(4), 'memberships', (d / d.sum()).round(3))
    d = np.array([norm.pdf(32, 20, 5) * .8, norm.pdf(32, 50, 10) * .2])
    print('basket 32, weights .8 and .2', d.round(5), (d / d.sum()).round(3))


def towns():
    km = np.array([0, 2, 4.2, 7, 12, 13])[:, None]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, method, ymax in ((axs[0], 'single', 7.2), (axs[1], 'complete', 15)):
        M = linkage(km, method)
        print(method, M[:, 2].round(2), 'three clusters', fcluster(M, 3, 'maxclust'))
        cut = (M[-3, 2] + M[-2, 2]) / 2
        dendrogram(M, ax=ax, labels=list('ABCDEF'), color_threshold=0, above_threshold_color=PLUM)
        ax.axhline(cut, color=ROSE, ls='--', lw=1.6)
        ax.text(64, cut + ymax * .018, 'cut into 3', color=ROSE_T, ha='right')
        ax.set(title=f'{method.capitalize()} linkage', ylabel='merge distance, km', ylim=(0, ymax), xlim=(0, 65),
               xlabel='town')
        ax.tick_params(axis='x', labelsize=11)
    for c in (c for ax in axs for c in ax.collections):
        c.set_linewidth(2)
    save(fig, '18i-dendrograms', 'Merge trees for six towns on one road')
    print('pairs for 100,000 rows', 100_000 * 99_999 // 2, 'GB at 8 bytes', 100_000 * 99_999 / 2 * 8 / 1e9)


def crescents():
    M, truth = make_moons(300, noise=.06, random_state=1)
    rng = np.random.default_rng(5)
    far = rng.uniform([-1.5, -1], [2.5, 1.5], (40, 2))
    far = far[np.sqrt(((far[:, None] - M) ** 2).sum(-1)).min(1) > .3][:12]
    P = np.vstack([M, far])
    km = KMeans(2, n_init=20, random_state=0).fit_predict(P)
    wrong = (km[:300] != truth).sum()
    print('k-means on wrong crescent', min(wrong, 300 - wrong), 'of 300, scattered points', len(far))
    for eps in (.1, .2, .3):
        d = DBSCAN(eps=eps, min_samples=5).fit(P)
        print('eps', eps, 'clusters', d.labels_.max() + 1, 'noise', (d.labels_ == -1).sum(),
              'agreement', round(adjusted_rand_score(truth, d.labels_[:300]), 3))
    db = DBSCAN(eps=.2, min_samples=5).fit_predict(P)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, labels, t in ((axs[0], km, 'K-means with 2 clusters'), (axs[1], db, 'DBSCAN with radius 0.2')):
        for j in (0, 1):
            ax.scatter(*P[labels == j].T, color=COLORS[j], marker=MARKERS[j], s=20, alpha=.85)
        if (labels == -1).any():
            ax.scatter(*P[labels == -1].T, color=INK, marker='x', s=36)
            x, y = min(P[labels == -1], key=lambda p: np.hypot(p[0] - .13, p[1] + .88))
            ax.text(x + .1, y, 'noise', color=INK, va='center')
        ax.set_title(t, fontsize=11)
        ax.set_aspect('equal')
        ax.set(xlabel='first feature')
    axs[0].set_ylabel('second feature')
    save(fig, '18i-two-crescents', 'Two crescents and twelve scattered points')


if __name__ == '__main__':
    six_numbers()
    kmeans_on_customers()
    number_of_clusters()
    mixture()
    towns()
    crescents()
