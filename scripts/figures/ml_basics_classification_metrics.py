"""Figures for Machine Learning Basics, chapter 5 (Classification Metrics).

Run from the repo root:  python3 scripts/figures/ml_basics_classification_metrics.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from ml_basics_style import CYAN, CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, save

sigmoid = lambda z: 1 / (1 + np.exp(-z))


def rates(name, tp, fp, fn, tn):
    p, r = tp / (tp + fp), tp / (tp + fn)
    print(f'{name}: accuracy {(tp + tn) / (tp + fp + fn + tn):.4f} precision {p:.4f} recall {r:.4f} '
          f'F1 {2 * p * r / (p + r):.4f} FPR {fp / (fp + tn):.4f}')


def screening():
    """Made-up screening data: 10,000 people, 1,000 sick. The score is the true chance of being sick."""
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(9000, int), np.ones(1000, int)]
    x = np.r_[rng.normal(0, 1, 9000), rng.normal(2, 1, 1000)]
    return y, sigmoid(2 * x - 2 + np.log(.1 / .9))


def threshold():
    y, p = screening()
    ts = np.arange(.005, .9, .005)
    fn = np.array([((p < t) & (y == 1)).sum() for t in ts])
    fp = np.array([((p >= t) & (y == 0)).sum() for t in ts])
    cost = (20 * fn + fp) / len(y)
    for t in (.5, .2, .05):
        flag = p >= t
        m, f = (~flag & (y == 1)).sum(), (flag & (y == 0)).sum()
        print(f'threshold {t}: missed {m} false alarms {f} total {20 * m + f} cost/person {(20 * m + f) / len(y):.3f}')
        rates('   ', 1000 - m, f, m, 9000 - f)
    print('lowest cost at', ts[cost.argmin()].round(3), cost.min().round(3), '| formula', round(1 / 21, 4))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ts, cost, color=PLUM, lw=2.4)
    ax.plot(ts, 20 * fn / len(y), color=ROSE, lw=1.6)
    ax.plot(ts, fp / len(y), color=SAGE, lw=1.6)
    ax.text(.60, np.interp(.60, ts, cost) + .07, 'total', color=PLUM, ha='right', fontsize=11)
    ax.text(.62, np.interp(.62, ts, 20 * fn / len(y)) - .12, 'missed cases', color=ROSE_T, fontsize=11)
    ax.text(.3, .1, 'false alarms', color=SAGE_T, fontsize=11)
    ax.axvline(1 / 21, color=GREY, ls=':', lw=1.2)
    ax.text(.06, 1.62, 'threshold 1/21', color=MUTED, fontsize=10)
    ax.set(xlabel='threshold', ylabel='average cost per person', xlim=(0, .9), ylim=(0, 1.75))
    save(fig, '18e-cost-by-threshold', 'Screening cost by threshold')


def roc():
    y, p = screening()
    print('AUC', roc_auc_score(y, p).round(4))
    f, t, _ = roc_curve(y, p)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    z = np.log(p / (1 - p))
    bins = np.linspace(z.min(), z.max(), 46)
    axs[0].hist(z[y == 0], bins, density=True, color=GREY, alpha=.65)
    axs[0].hist(z[y == 1], bins, density=True, color=ROSE, alpha=.65)
    axs[0].text(-7.2, .17, 'healthy', color=MUTED, ha='right', fontsize=11)
    axs[0].text(1.8, .17, 'sick', color=ROSE_T, fontsize=11)
    axs[0].set(title='Scores', xlabel='predicted probability, log odds scale', ylabel='density within each group', ylim=(0, .24))
    ticks = np.array([.0001, .01, .5, .99])
    axs[0].set_xticks(np.log(ticks / (1 - ticks)), ['0.0001', '0.01', '0.5', '0.99'])
    axs[1].fill_between(f, t, color=PLUM, alpha=.1, lw=0)
    axs[1].plot(f, t, color=PLUM, lw=2.2)
    axs[1].plot([0, 1], [0, 1], color=GREY, ls='--', lw=1.2)
    axs[1].text(.56, .47, 'random scores', color=MUTED, rotation=0)
    for th in (.5, .2, .05):
        a, b = (p[y == 0] >= th).mean(), (p[y == 1] >= th).mean()
        axs[1].scatter([a], [b], color=PLUM, s=42, zorder=3)
        axs[1].annotate(f'threshold {th}', (a, b), xytext=(11, -9), textcoords='offset points', fontsize=10)
    axs[1].set(title=f'ROC curve, AUC {roc_auc_score(y, p):.2f}', xlabel='false positive rate',
               ylabel='true positive rate (recall)', xlim=(-.01, 1), ylim=(0, 1.02))
    save(fig, '18e-scores-and-roc-curve', 'Screening scores and their ROC curve')


def precision_recall():
    y, p = screening()
    sick = np.flatnonzero(y)
    keep = np.r_[np.flatnonzero(y == 0), np.random.default_rng(1).choice(sick, 91, replace=False)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for yy, pp, c, name in ((y, p, PLUM, '10% sick'), (y[keep], p[keep], CYAN, '1% sick')):
        auc, ap = roc_auc_score(yy, pp), average_precision_score(yy, pp)
        flag = pp >= .2
        tp, fp = (flag & (yy == 1)).sum(), (flag & (yy == 0)).sum()
        print(name, 'share', yy.mean().round(4), 'AUC', auc.round(4), 'AP', ap.round(4), '| threshold .2: TP', tp, 'FP', fp,
              'recall', (tp / yy.sum()).round(3), 'precision', (tp / (tp + fp)).round(3))
        f, t, _ = roc_curve(yy, pp)
        axs[0].plot(f, t, color=c, lw=2, label=f'{name}, AUC {auc:.2f}')
        pr, re, _ = precision_recall_curve(yy, pp)
        axs[1].plot(re, pr, color=c, lw=2, label=f'{name}, average precision {ap:.2f}')
        axs[1].axhline(yy.mean(), color=c, lw=1, ls=':')
    axs[0].plot([0, 1], [0, 1], color=GREY, ls='--', lw=1)
    axs[0].set(title='ROC curve', xlabel='false positive rate', ylabel='true positive rate (recall)')
    axs[1].set(title='Precision-recall curve', xlabel='recall', ylabel='precision', ylim=(0, 1.16), yticks=np.arange(0, 1.1, .2))
    axs[0].legend(frameon=False, loc='lower right', fontsize=10)
    axs[1].legend(frameon=False, loc='upper right', fontsize=10)
    save(fig, '18e-roc-and-precision-recall', 'The same model with common and rare positives')


def calibration():
    rng = np.random.default_rng(4)
    careful = rng.beta(1.1, 1.9, 5000)
    rain = (rng.random(5000) < careful).astype(int)
    bold = sigmoid(2.5 * np.log(careful / (1 - careful)))
    print('rainy share', rain.mean().round(3))
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=1.2)
    for q, c, name in ((careful, SAGE, 'careful'), (bold, ROSE, 'overconfident')):
        b = np.minimum((q * 10).astype(int), 9)
        mx = [q[b == i].mean() for i in range(10)]
        my = [rain[b == i].mean() for i in range(10)]
        print(name, 'AUC', roc_auc_score(rain, q).round(4), 'Brier', brier_score_loss(rain, q).round(3),
              'accuracy', ((q >= .5) == rain).mean().round(4))
        for i in range(10):
            print(f'   {i / 10:.1f} n={(b == i).sum():4d} said {mx[i]:.3f} rained {my[i]:.3f}')
        ax.plot(mx, my, color=c, marker='o', ms=5, lw=2)
    ax.text(.34, .27, 'careful', color=SAGE_T, fontsize=11)
    ax.text(.05, .44, 'overconfident', color=ROSE_T, fontsize=11)
    ax.text(.16, .1, 'perfect match', color=MUTED, fontsize=10)
    ax.set(xlabel='average forecast in the group', ylabel='share of those days with rain', xlim=(0, 1), ylim=(0, 1.02))
    print('always base rate Brier', (rain.mean() * (1 - rain.mean())).round(3))
    save(fig, '18e-reliability-diagram', 'Reliability of two rain forecasters')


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
    save(fig, '18e-bootstrap-comparison', 'Bootstrap accuracy of two spam filters')


def small_ranking():
    spam, other = np.array([.9, .6, .3]), np.array([.7, .4, .2, .1])
    y, s = np.r_[np.ones(3), np.zeros(4)], np.r_[spam, other]
    print('small list: pairs won', (spam[:, None] > other).sum(), 'AUC', roc_auc_score(y, s), 'AP', average_precision_score(y, s).round(4))


if __name__ == '__main__':
    rates('fraud', 40, 60, 10, 9890)
    rates('spam', 80, 40, 20, 860)
    rates('spam, flag everything', 100, 900, 0, 0)
    small_ranking()
    threshold()
    roc()
    precision_recall()
    calibration()
    bootstrap()
