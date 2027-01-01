"""Figures for Machine Learning Fundamentals, chapter 7 (Support Vector Machines).

Run from the repo root:  python3 scripts/figures/ml_basics_support_vector_machines.py
Writes 18g-*.png to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from ml_basics_style import CYAN_T, GREY, INK, MUTED, PLUM, ROSE, SAGE, SAGE_T, plt, save

# Made-up peaches: softness and redness, each rated 0 to 10. +1 is ripe, -1 is unripe.
X = np.array([[7, 6], [9, 5], [5, 8], [8, 8], [6, 9], [9, 9], [3, 4], [7, 1], [1, 2], [4, 2], [1, 4], [5, 1]], float)
y = np.array([1] * 6 + [-1] * 6)
ODD = np.array([5.0, 3.0])  # a ripe peach that is firm and pale
SHADE = ListedColormap(['#fdf1f2', '#edf4ee'])


def linear(X, y, C):
    m = SVC(kernel='linear', C=C, tol=1e-9).fit(X, y)
    return m, m.coef_[0], m.intercept_[0]


def points(ax, P, t, names=('ripe', 'unripe'), size=46):
    ax.scatter(*P[t == 1].T, color=SAGE, s=size, zorder=3, label=names[0])
    ax.scatter(*P[t == -1].T, color=ROSE, s=size + 6, marker='^', zorder=3, label=names[1])


def line(ax, w, b, level=0, **kw):
    g = np.linspace(-1, 11, 2)
    ax.plot(g, (level - b - w[0] * g) / w[1], **kw)


def gap(ax, w, b):
    """The boundary, its two edges and the shaded street between them."""
    g = np.linspace(-1, 11, 2)
    ax.fill_between(g, (-1 - b - w[0] * g) / w[1], (1 - b - w[0] * g) / w[1], color='#f1eaf3', zorder=0)
    line(ax, w, b, color=INK, lw=1.7)
    for level in (-1, 1):
        line(ax, w, b, level, color=PLUM, lw=1.2, ls='--')


def frame(ax, title):
    ax.set(xlim=(0, 10.4), ylim=(0, 10.4), xlabel='softness', title=title)
    ax.set_aspect('equal')


def two_boundaries():
    for name, w, b in (('redness only', [0, 1], -4.5), ('sum', [1, 1], -10), ('widest', [.3, .4], -3.5)):
        w = np.array(w, float)
        d = y * (X @ w + b) / np.linalg.norm(w)
        print(f'{name}: margin {d.min():.3f}, training errors {(d < 0).sum()}')
    m, w, b = linear(X, y, 1e4)
    print('hard margin w', w.round(4), 'b', round(b, 4), 'margin', round(1 / np.linalg.norm(w), 4),
          'support', m.support_vectors_.tolist(), 'alpha*y', m.dual_coef_.round(4), 'scores', (X @ w + b).round(2))
    rest = [0, 6, 7]
    print('fit on the 3 support vectors only', linear(X[rest], y[rest], 1e4)[1:])
    for name, k in (('softness', [10, 1]), ('redness', [1, 10])):  # one feature rated 0 to 100
        m10, w10, b10 = linear(X * k, y, 1e4)
        print(f'{name} times 10: w in original units {(w10 * k).round(3)} b {b10:.3f}',
              'support', (m10.support_vectors_ / k).tolist())

    fig, axs = plt.subplots(1, 2, figsize=(10, 5.9))
    points(axs[0], X, y)
    gap(axs[0], np.array([1e-9, 2.0]), -9.0)
    frame(axs[0], 'A boundary with margin 0.5')
    points(axs[1], X, y)
    gap(axs[1], w, b)
    sv = m.support_vectors_
    axs[1].scatter(*sv.T, s=170, facecolor='none', edgecolor=PLUM, lw=1.6, zorder=4, label='closest points')
    frame(axs[1], 'The widest gap, margin 2')
    axs[0].set_ylabel('redness')
    axs[1].legend(frameon=True, edgecolor='white', framealpha=1, fontsize=9, loc='upper right', bbox_to_anchor=(1.0, 1.0))
    save(fig, '18g-two-boundaries', 'Two boundaries without training errors')


def soft_margins():
    P, t = np.vstack([X, ODD]), np.append(y, 1)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.9))
    for ax, C in zip(axs, (1000, 1, .01)):
        m, w, b = linear(P, t, C)
        s = t * (P @ w + b)
        slack = np.maximum(0, 1 - s)
        slack[slack < 1e-6] = 0
        print(f'C={C}: w {w.round(3)} b {b:.3f} margin {1 / np.linalg.norm(w):.2f} odd score {s[-1]:.2f} '
              f'inside or wrong {(slack > 0).sum()} wrong {(s < 0).sum()} penalty {w @ w / 2:.3f} slack {slack.sum():.3f} '
              f'odd alpha {m.dual_coef_[0][list(m.support_).index(len(P) - 1)]:.3f}')
        points(ax, P, t, size=32)
        gap(ax, w, b)
        ax.scatter(*ODD, s=150, facecolor='none', edgecolor=CYAN_T, lw=1.7, zorder=4)
        frame(ax, f'C = {C:,}, margin {1 / np.linalg.norm(w):.1f}')
    axs[0].set_ylabel('redness')
    axs[0].annotate('odd peach', ODD, xytext=(6.1, 3.25), color=CYAN_T, fontsize=10)
    axs[0].legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0, 1.0), handletextpad=.2)
    for C in (.01, .1, 1, 10, 100, 1000):
        _, w, b = linear(P, t, C)
        print('  C', C, 'margin', round(1 / np.linalg.norm(w), 3))
    save(fig, '18g-soft-margins', 'The same peaches under three values of C')


def losses():
    for s in (4, 2, 1, .5, 0, -1, -3):
        print(f'signed score {s}: hinge {max(0, 1 - s):.3f}  cross entropy {np.log1p(np.exp(-s)):.3f}')
    g = np.linspace(-3, 4, 400)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(g, np.maximum(0, 1 - g), color=PLUM, lw=2.4)
    ax.plot(g, np.log1p(np.exp(-g)), color=SAGE, lw=2.4)
    s = np.array([2, .5, -1])
    ax.scatter(s, np.maximum(0, 1 - s), color=PLUM, s=45, zorder=3)
    ax.axvline(0, color=GREY, lw=.9, ls=':')
    ax.axvline(1, color=GREY, lw=.9, ls=':')
    ax.text(-1.45, 2.75, 'hinge loss', color=PLUM, fontsize=11)
    ax.text(-2.6, 1.55, 'cross entropy', color=SAGE_T, fontsize=11)
    ax.text(-.06, 3.75, 'wrong side', ha='right', color=MUTED)
    ax.text(.5, 3.75, 'in the gap', ha='center', color=MUTED)
    ax.text(1.06, 3.75, 'clear of the gap', color=MUTED)
    ax.set(xlabel='signed score $y\\,z$', ylabel='loss', ylim=(-.1, 4.05), xlim=(-3, 4))
    save(fig, '18g-hinge-and-cross-entropy', 'Hinge loss and cross entropy')


def ring():
    rng = np.random.default_rng(4)
    a = rng.uniform(0, 2 * np.pi, 100)
    r = np.r_[1.15 * np.sqrt(rng.uniform(0, 1, 40)), rng.uniform(1.75, 2.7, 60)]
    P = np.c_[r * np.cos(a), r * np.sin(a)]
    t = np.r_[np.ones(40, int), -np.ones(60, int)]
    flat = SVC(kernel='linear', C=1).fit(P, t)
    m = SVC(kernel='linear', C=100).fit(P ** 2, t)
    quad = SVC(kernel='poly', degree=2, gamma=1, coef0=0, C=100).fit(P, t)
    print('ring: linear', flat.score(P, t), 'all uncomfortable', (t == -1).mean(), 'squares', m.score(P ** 2, t),
          'quadratic kernel', quad.score(P, t))
    w, b = m.coef_[0], m.intercept_[0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.9))
    points(axs[0], P, t, ('comfortable', 'uncomfortable'), 30)
    g = np.linspace(-3, 3, 400)
    U, V = np.meshgrid(g, g)
    axs[0].contour(U, V, w[0] * U ** 2 + w[1] * V ** 2 + b, levels=[0], colors=INK, linewidths=1.7)
    axs[0].set(xlim=(-3, 3), ylim=(-3, 3.9), xlabel='temperature, difference from ideal',
               ylabel='humidity, difference from ideal', title='Original features')
    axs[0].legend(frameon=False, fontsize=9, loc='upper center', ncol=2)
    points(axs[1], P ** 2, t, size=30)
    q = np.linspace(0, -b / w[0], 2)
    axs[1].plot(q, (-b - w[0] * q) / w[1], color=INK, lw=1.7)
    axs[1].set(xlabel='temperature value squared', ylabel='humidity value squared', title='Squared features',
               xlim=(-.15, 7.6), ylim=(-.15, 7.6))
    for ax in axs:
        ax.set_aspect('equal')
    save(fig, '18g-ring-and-squared-features', 'A ring before and after squaring the features')
    a_, c_ = np.array([1., 2.]), np.array([3., 1.])
    phi = lambda v: np.array([v[0] ** 2, v[1] ** 2, np.sqrt(2) * v[0] * v[1]])
    print('kernel check', (a_ @ c_) ** 2, phi(a_), phi(c_), phi(a_) @ phi(c_), 'products of 100 features', 100 * 101 // 2)


def rooms(n, seed):
    """Comfortable near the middle, with readings noisy enough that the groups overlap."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(-3, 3, (n, 2))
    return P, np.where(np.hypot(*P.T) + rng.normal(0, .45, n) < 1.7, 1, -1)


def rbf():
    for gam in (.3, 1, 30):
        print('similarity, gamma', gam, [(d, float(np.exp(-gam * d * d).round(3))) for d in (.5, 1, 2)])
    P, t = rooms(150, 0)
    Q, u = rooms(5000, 1)
    print('best possible on the test rooms', np.mean(np.where(np.hypot(*Q.T) < 1.7, 1, -1) == u),
          'always uncomfortable', (u == -1).mean(), 'train', (t == -1).mean())
    for gam in (.001, .01, .1, .3, 1, 3, 10, 30, 100):
        m = SVC(C=1, gamma=gam).fit(P, t)
        print(f'  gamma {gam}: train {m.score(P, t):.3f} test {m.score(Q, u):.3f} support {len(m.support_)}')
    for C in (1, 10, 100, 1000):
        m = SVC(C=C, gamma=.01).fit(P, t)
        print(f'  gamma 0.01, C {C}: train {m.score(P, t):.3f} test {m.score(Q, u):.3f}')
    g = np.linspace(-3, 3, 400)
    G = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.9))
    for ax, gam in zip(axs, (.01, .3, 30)):
        m = SVC(C=1, gamma=gam).fit(P, t)
        Z = m.decision_function(G).reshape(400, 400)
        ax.contourf(g, g, np.sign(Z), levels=[-2, 0, 2], cmap=SHADE)
        if Z.max() > 0:
            ax.contour(g, g, Z, levels=[0], colors=INK, linewidths=1.3)
        points(ax, P, t, ('comfortable', 'uncomfortable'), 16)
        ax.set(title=f'$\\gamma$ = {gam}\ntraining {m.score(P, t):.0%}, test {m.score(Q, u):.0%}', xlabel='temperature')
        ax.set_aspect('equal')
    axs[0].set_ylabel('humidity')
    marks, names = axs[0].get_legend_handles_labels()
    marks += [Patch(color=SHADE(1)), Patch(color=SHADE(0))]
    fig.legend(marks, names + ['predicted comfortable', 'predicted uncomfortable'], loc='upper center', ncol=4,
               frameon=False, fontsize=10, bbox_to_anchor=(.5, .935))
    save(fig, '18g-rbf-gamma', 'RBF boundaries for three values of gamma')


def cost():
    for n in (1000, 10_000, 100_000):
        print('kernel matrix', n, n * n * 8 / 1e9, 'GB')
    for n in (500, 1000, 2000, 4000, 8000):
        P, t = rooms(n, 2)
        print('rooms', n, 'support vectors', len(SVC(C=1, gamma=.3).fit(P, t).support_))
    D, t = load_digits(return_X_y=True)
    A, B, c, d = train_test_split(D / 16, t, test_size=.25, random_state=0, stratify=t)
    for kernel in ('linear', 'rbf'):
        m = SVC(kernel=kernel).fit(A, c)
        print('digits', kernel, 'wrong', (m.predict(B) != d).sum(), 'of', len(d), 'acc', round(m.score(B, d), 4),
              'support', len(m.support_), 'of', len(A))


if __name__ == '__main__':
    two_boundaries()
    soft_margins()
    losses()
    ring()
    rbf()
    cost()
