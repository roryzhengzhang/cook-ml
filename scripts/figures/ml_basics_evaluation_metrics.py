"""Figures for Machine Learning Fundamentals, chapter 5 (Evaluation Metrics).

Run from the repo root:  python3 scripts/figures/ml_basics_evaluation_metrics.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import QuantileRegressor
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


def small_ranking():
    spam, other = np.array([.9, .6, .3]), np.array([.7, .4, .2, .1])
    y, s = np.r_[np.ones(3), np.zeros(4)], np.r_[spam, other]
    print('small list: pairs won', (spam[:, None] > other).sum(), 'AUC', roc_auc_score(y, s), 'AP', average_precision_score(y, s).round(4))


def classes():
    """Rows are the truth (billing, login, fraud), columns the answer."""
    C = np.array([[760, 35, 5], [30, 148, 2], [12, 3, 5]])
    tp = np.diag(C)
    p, r = tp / C.sum(0), tp / C.sum(1)
    f = 2 * p * r / (p + r)
    n = C.sum(1)
    print('rows', n, 'cols', C.sum(0), 'precision', p.round(3), 'recall', r.round(3), 'F1', f.round(3))
    print('accuracy/micro', (tp.sum() / C.sum()).round(3), 'macro', f.mean().round(3), 'weighted', (f @ n / n.sum()).round(3))


def percentage_errors():
    """One guess for many bakery days. Which constant guess looks best depends on the metric."""
    y = np.maximum(1, np.random.default_rng(0).lognormal(np.log(100), .6, 20000).round())
    g = np.arange(20, 200)
    mape = np.array([np.mean(np.abs(y - v) / y) for v in g]) * 100
    mae = np.array([np.mean(np.abs(y - v)) for v in g])
    rmse = np.array([np.sqrt(np.mean((y - v) ** 2)) for v in g])
    print('mean', y.mean().round(1), 'median', np.median(y))
    for n, m in (('MAPE', mape), ('MAE', mae), ('RMSE', rmse)):
        print(n, 'best guess', g[m.argmin()], 'value', m.min().round(1))
    best = g[mape.argmin()]
    print('share of days above the MAPE guess', np.mean(y > best).round(3), 'MAPE of median guess', mape[g == 100].round(1))
    fig, ax = plt.subplots(figsize=(8, 4.1))
    for m, c, t, n, dy in ((mape, ROSE, ROSE_T, 'MAPE', 0), (mae, PLUM, PLUM, 'MAE', 0), (rmse, SAGE, SAGE_T, 'RMSE', 0)):
        r = m / m.min()
        ax.plot(g, r, color=c, lw=2.3)
        ax.plot(g[m.argmin()], 1, 'o', color=c, ms=8)
        ax.text(g[m.argmin()], .955, f'{n}\n{g[m.argmin()]}', color=t, ha='center', va='top')
    ax.set(xlabel='loaves predicted for every day', ylabel='error, relative to the lowest', ylim=(.82, 1.75), xlim=(30, 180))
    save(fig, '18e-best-guess-by-metric', 'The best single guess under three metrics')


def quantiles():
    rng = np.random.default_rng(1)

    def sample(n):
        d = rng.uniform(1, 10, n)
        return d, 12 + 3 * d + d * rng.gamma(2, .9, n)
    d, t = sample(1500)
    dn, tn = sample(20000)
    grid = np.linspace(1, 10, 50)
    fit = {q: QuantileRegressor(quantile=q, alpha=0, solver='highs').fit(d[:, None], t) for q in (.1, .5, .9)}
    lo, mid, hi = (fit[q].predict(dn[:, None]) for q in (.1, .5, .9))
    print('inside 10-90 band', np.mean((tn >= lo) & (tn <= hi)).round(3), 'late vs 90%', np.mean(tn > hi).round(3), 'late vs median', np.mean(tn > mid).round(3))
    for k in (2, 9):
        print('km', k, [fit[q].predict([[k]])[0].round(1) for q in (.1, .5, .9)])
    near, far = dn < 3, dn > 8
    w = (hi - lo).mean() / 2
    print('constant band: near', np.mean(np.abs(tn - mid)[near] <= w).round(3), 'far', np.mean(np.abs(tn - mid)[far] <= w).round(3),
          'quantile band: near', np.mean(((tn >= lo) & (tn <= hi))[near]).round(3), 'far', np.mean(((tn >= lo) & (tn <= hi))[far]).round(3))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.scatter(d[:500], t[:500], s=9, color=GREY, alpha=.5, lw=0)
    p = {q: f.predict(grid[:, None]) for q, f in fit.items()}
    ax.fill_between(grid, p[.1], p[.9], color=PLUM, alpha=.13, lw=0)
    for q, c, tc, n in ((.9, ROSE, ROSE_T, '90%'), (.5, PLUM, PLUM, '50%'), (.1, SAGE, SAGE_T, '10%')):
        ax.plot(grid, p[q], color=c, lw=2.3)
        ax.text(10.1, p[q][-1], n, color=tc, va='center')
    ax.set(xlabel='distance, km', ylabel='delivery time, minutes', xlim=(.8, 10.8))
    save(fig, '18e-quantile-predictions', 'Delivery time quantiles by distance')


def ranking():
    disc = 1 / np.log2(np.arange(2, 5))
    dcg = lambda rel: float((np.array(rel) * disc[:len(rel)]).sum())
    print('discounts', disc.round(3))
    for n, rel in (('A', [3, 0, 2]), ('B', [0, 2, 3]), ('ideal', [3, 2, 0])):
        print(n, 'DCG', round(dcg(rel), 3), 'NDCG', round(dcg(rel) / dcg([3, 2, 0]), 3))
    print('MRR', np.mean([1, 1 / 3, 1 / 2]).round(3))


if __name__ == '__main__':
    rates('fraud', 40, 60, 10, 9890)
    rates('spam', 80, 40, 20, 860)
    rates('spam, flag everything', 100, 900, 0, 0)
    small_ranking()
    threshold()
    roc()
    precision_recall()
    calibration()
    classes()
    percentage_errors()
    quantiles()
    ranking()
