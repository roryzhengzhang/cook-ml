"""Figures for Machine Learning Fundamentals, chapter 4 (Logistic Regression).

Run from the repo root:  python3 scripts/figures/ml_basics_logistic_regression.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from ml_basics_style import (GREY, INK, MUTED, OUT, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, plt, save)

# Made-up exam results: hours studied, and 1 for a pass.
HOURS = np.arange(1, 11).astype(float)
PASSED = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit(X, y, **kw):
    """Logistic regression with no penalty, unless one is asked for."""
    return LogisticRegression(**{'C': np.inf, 'tol': 1e-10, 'max_iter': 10000, **kw}).fit(X, y)


def straight_line():
    far_h, far_y = np.append(HOURS, 30), np.append(PASSED, 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    for ax, h, y, title in ((axs[0], HOURS, PASSED, 'Ten students'),
                            (axs[1], far_h, far_y, 'One more, who studied 30 hours')):
        slope, icpt = np.polyfit(h, y, 1)
        cut = (.5 - icpt) / slope
        print(f'line: slope {slope:.4f} intercept {icpt:.4f} crosses 0.5 at {cut:.2f};',
              {k: round(float(slope * k + icpt), 3) for k in (1, 6, 12, 30)})
        grid = np.array([0, h.max() + 2.5])
        ax.axhspan(1, 1.5, color=ROSE, alpha=.16, lw=0)
        ax.axhspan(-.35, 0, color=ROSE, alpha=.16, lw=0)
        ax.plot(grid, slope * grid + icpt, color=PLUM, lw=2.2)
        ax.scatter(h, y, color=[SAGE if v else GREY for v in y], s=42, zorder=3)
        ax.plot([cut, cut], [-.35, .5], color=INK, lw=1, ls='--')
        ax.annotate(f'0.5 at {cut:.1f} hours', (cut, .5), xytext=(10, -14), textcoords='offset points', fontsize=9.5)
        ax.set(title=title, xlabel='hours studied', xlim=(0, grid[1]), ylim=(-.35, 1.5))
    axs[0].set_ylabel('predicted value')
    axs[0].text(4.5, .06, 'failed', color=MUTED, fontsize=9.5)
    axs[0].text(3.55, .86, 'passed', color=SAGE_T, fontsize=9.5)
    axs[0].text(.4, 1.36, 'impossible as a probability', color=ROSE_T, fontsize=9.5)
    save(fig, '18d-straight-line-on-yes-no-labels', 'A straight line fitted to yes or no labels')
    m = fit(far_h[:, None], far_y)
    print('logistic with the 30-hour student', m.coef_, m.intercept_, 'half at', -m.intercept_ / m.coef_[0])


def sigmoid_curve():
    m = fit(HOURS[:, None], PASSED)
    w, b = m.coef_[0, 0], m.intercept_[0]
    print(f'logistic: w {w:.4f} b {b:.4f} half at {-b / w:.3f} odds ratio {np.exp(w):.4f}')
    for z in (-4, -2, -1, 0, 1, 2, 4):
        print('sigmoid', z, sigmoid(z).round(3))
    for h in (1, 2, 5, 6, 9, 10, 12, 30):
        z = w * h + b
        print(f'  {h} h: z {z:.2f} odds {np.exp(z):.3f} p {sigmoid(z):.3f}')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    z = np.linspace(-6, 6, 300)
    axs[0].plot(z, sigmoid(z), color=PLUM, lw=2.4)
    for v, off, ha in ((-2, (-8, 8), 'right'), (0, (10, -5), 'left'), (2, (8, -14), 'left')):
        axs[0].scatter([v], [sigmoid(v)], color=PLUM, s=38, zorder=3)
        axs[0].annotate(f'z = {v}, p = {sigmoid(v):.2f}'.replace('-', '\u2212'), (v, sigmoid(v)), xytext=off, ha=ha,
                        textcoords='offset points', fontsize=9.5)
    axs[0].set(title='The function', xlabel='score z', ylabel='probability', ylim=(-.06, 1.06))
    g = np.linspace(0, 12, 300)
    slope, icpt = np.polyfit(HOURS, PASSED, 1)
    axs[1].plot(g, slope * g + icpt, color=GREY, lw=1.5, ls='--')
    axs[1].plot(g, sigmoid(w * g + b), color=PLUM, lw=2.4)
    axs[1].scatter(HOURS, PASSED, color=[SAGE if v else GREY for v in PASSED], s=42, zorder=3)
    axs[1].text(8.2, .69, 'straight line', color=MUTED, fontsize=9.5)
    axs[1].text(4.9, .25, 'sigmoid of a linear score', color=PLUM, fontsize=9.5)
    axs[1].set(title='Fitted to the exam results', xlabel='hours studied', ylabel='probability of passing',
               xlim=(0, 12), ylim=(-.2, 1.3))
    save(fig, '18d-sigmoid-and-exam-fit', 'The sigmoid function')


def coins():
    for p in (.5, .7, .9):
        print('7 heads of 10 at', p, p ** 7 * (1 - p) ** 3, 'log', (7 * np.log(p) + 3 * np.log(1 - p)).round(2))
    m = fit(HOURS[:, None], PASSED)
    p = m.predict_proba(HOURS[:, None])[:, 1]
    print('likelihood of exam data', np.prod(np.where(PASSED, p, 1 - p)), 'at p=.5', .5 ** 10,
          'mean cross entropy', -np.log(np.where(PASSED, p, 1 - p)).mean())


def cost():
    for p in (.99, .9, .5, .1, .01):
        print(f'true label 1, p={p}: cross entropy {-np.log(p):.3f} squared {(1 - p) ** 2:.3f}',
              f'slope in z: CE {p - 1:.4f} squared {-2 * (1 - p) * p * (1 - p):.4f}')
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    p = np.linspace(.004, 1, 500)
    axs[0].plot(p, -np.log(p), color=PLUM, lw=2.3)
    axs[0].plot(p, (1 - p) ** 2, color=SAGE, lw=2.3)
    axs[0].text(.13, 2.35, 'cross entropy', color=PLUM)
    axs[0].text(.03, .22, 'squared error', color=SAGE_T)
    axs[0].set(title='Loss', xlabel='predicted probability of passing', ylabel='loss', ylim=(0, 5.2), xlim=(0, 1))
    z = np.linspace(-8, 5, 400)
    q = sigmoid(z)
    axs[1].plot(z, 1 - q, color=PLUM, lw=2.3)
    axs[1].plot(z, 2 * (1 - q) ** 2 * q, color=SAGE, lw=2.3)
    axs[1].text(-7.7, .9, 'cross entropy', color=PLUM)
    axs[1].text(-7.7, .07, 'squared error', color=SAGE_T)
    axs[1].set(title='Push on the score', xlabel='score z', ylabel='size of the slope', ylim=(0, 1.08))
    save(fig, '18d-cost-of-a-wrong-probability', 'Two losses for a student who passed')


def gradient_step():
    h, y = np.array([1., 3.]), np.array([0, 1])
    w = b = 0.
    for step in range(3):
        p = sigmoid(w * h + b)
        losses = -np.log(np.where(y, p, 1 - p))
        gw, gb = ((p - y) * h).mean(), (p - y).mean()
        print(f'step {step}: w {w:.3f} b {b:.3f} p {p.round(3)} losses {losses.round(3)} mean {losses.mean():.3f}',
              f'gw {gw:.3f} gb {gb:.3f}')
        w, b = w - gw, b - gb


def separable():
    h, y = np.arange(1., 7), np.array([0, 0, 0, 1, 1, 1])
    w = b = 0.
    for step in range(1, 100001):
        p = sigmoid(w * h + b)
        w, b = w - .1 * ((p - y) * h).mean(), b - .1 * (p - y).mean()
        if step in (100, 1000, 10000, 100000):
            p = sigmoid(w * h + b)
            print(f'separable, {step} steps: w {w:.2f} loss {-np.log(np.where(y, p, 1 - p)).mean():.5f}')
    print('separable, scikit-learn default penalty: w', fit(h[:, None], y, C=1.).coef_)


def boundary():
    d = load_breast_cancer()
    cols = [list(d.feature_names).index(n) for n in ('mean radius', 'mean texture')]
    X, y = d.data[:, cols], 1 - d.target          # 1 means malignant
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    m = fit((Xtr - mu) / sd, ytr)
    print('cancer', len(y), len(ytr), len(yte), 'malignant in test', yte.sum(), 'w', m.coef_, 'b', m.intercept_, 'sd', sd)
    p = m.predict_proba((Xte - mu) / sd)[:, 1]
    for t in (.5, .2, .1):
        print(f'threshold {t}: cutoff on z {np.log(t / (1 - t)):.3f} missed {((p < t) & (yte == 1)).sum()}',
              f'false alarms {((p >= t) & (yte == 0)).sum()}')
    w = m.coef_[0] / sd
    b = m.intercept_[0] - w @ mu
    fig, ax = plt.subplots(figsize=(8.4, 5))
    ax.scatter(*Xte[yte == 0].T, color=SAGE, s=26, alpha=.8, label='benign')
    ax.scatter(*Xte[yte == 1].T, color=ROSE, edgecolor=ROSE_T, lw=.6, s=34, marker='^', label='malignant')
    ty = np.array([9., 34.])
    for t, ls in ((.5, '-'), (.1, '--')):
        tx = (np.log(t / (1 - t)) - b - w[1] * ty) / w[0]
        ax.plot(tx, ty, color=INK, lw=1.6, ls=ls)
        ax.annotate(f'p = {t}', (tx[1], ty[1]), xytext=(0, 4), textcoords='offset points', ha='center')
    ax.set(xlabel='mean radius of the cell nuclei', ylabel='mean texture (variation in gray level)',
           ylim=(9, 36), xlim=(6.5, 26))
    ax.legend(frameon=False, loc='lower right')
    save(fig, '18d-decision-boundary-and-threshold', 'Decision boundary at two thresholds')


def digits():
    s = np.array([2., 1., -1.])
    print('softmax', np.exp(s).round(3), np.exp(s).sum().round(3), (np.exp(s) / np.exp(s).sum()).round(3),
          'loss if first', -np.log(np.exp(s) / np.exp(s).sum()).round(3))
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X / 16, y, test_size=.25, stratify=y, random_state=0)
    m = LogisticRegression(max_iter=5000).fit(Xtr, ytr)
    P = m.predict_proba(Xte)
    hat = P.argmax(1)
    bad = hat != yte
    print('digits', len(ytr), len(yte), 'weights', m.coef_.size, 'test accuracy', m.score(Xte, yte), 'wrong', bad.sum(),
          'true labels of the wrong ones', yte[bad], 'read as', hat[bad])
    print('median top probability, right', np.median(P.max(1)[~bad]), 'wrong', np.median(P.max(1)[bad]),
          'most common class share', np.bincount(yte).max() / len(yte))
    lim = np.abs(m.coef_).max()
    cmap = LinearSegmentedColormap.from_list('w', [ROSE_T, ROSE, 'white', '#b48fbe', '#5d3369'])
    fig, axs = plt.subplots(2, 5, figsize=(9.4, 4.6))
    for c, ax in enumerate(axs.flat):
        im = ax.imshow(m.coef_[c].reshape(8, 8), cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_title(str(c), fontsize=12)
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set(visible=True, color=GREY, lw=.6)
    fig.suptitle('Pixel weights for each digit', fontsize=13.5, y=.98)
    fig.tight_layout(rect=(0, 0, .9, .97))
    bar = fig.colorbar(im, cax=fig.add_axes([.915, .12, .014, .7]))
    bar.outline.set_visible(False)
    bar.set_label('weight')
    fig.savefig(OUT / '18d-pixel-weights-for-each-digit.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    straight_line()
    sigmoid_curve()
    coins()
    cost()
    gradient_step()
    separable()
    boundary()
    digits()
