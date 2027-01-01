"""Figures for Machine Learning Fundamentals, chapter 2 (Linear Regression).

Run from the repo root:  python3 scripts/figures/ml_basics_linear_regression.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import numpy as np

from ml_basics_style import (GREY, INK, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, VIOLET, plt, save)

PX, PY = np.array([1, 2, 3.]), np.array([2, 3, 5.])


def fit(*columns, y):
    """Least squares with an intercept. Returns [b, w1, w2, ...]."""
    X = np.column_stack([np.ones(len(y)), *columns])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def three_points():
    b, w = fit(PX, y=PY)
    r = PY - (w * PX + b)
    print('three points: slope', w, 'intercept', b, 'residuals', r, 'SSE', (r**2).sum(),
          'R2', 1 - (r**2).sum() / ((PY - PY.mean())**2).sum(), 'at 4:', 4 * w + b)
    guess = PY - (PX + 1)
    print('  guess slope 1, intercept 1: residuals', guess, 'SSE', (guess**2).sum())
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (b_, w_), c, name in ((axs[0], (1, 1), ROSE, 'A guess: 1 + 1x'), (axs[1], (b, w), PLUM, 'Least squares: 0.33 + 1.5x')):
        res = PY - (b_ + w_ * PX)
        g = np.array([.5, 3.5])
        ax.plot(g, b_ + w_ * g, color=c, lw=2.2)
        for x, y, e in zip(PX, PY, res):
            if abs(e) > 1e-9:
                ax.plot([x, x], [y, y - e], color=INK, lw=1.6)
                big = abs(e) > .9
                ax.annotate(f'{e:+.2f}', (x, y - e / 2), xytext=(-8, -3) if big else (9, -13 if e > 0 else -16),
                            ha='right' if big else 'left', textcoords='offset points')
        ax.scatter(PX, PY, color=SAGE, s=55, zorder=3)
        ax.set_title(f'{name}\nsum of squared residuals {(res**2).sum():.2f}', fontsize=11)
        ax.set(xlabel='x', xticks=[1, 2, 3], xlim=(.4, 3.7), ylim=(0.8, 6))
    axs[0].set_ylabel('y')
    save(fig, '18b-residuals-of-two-lines', 'Residuals of two lines')


def rents():
    size = np.array([740, 760, 700, 810, 500, 1000.])
    age = np.array([45, 40, 8, 5, 15, 25.])
    y = np.array([1500, 1600, 2000, 2200, 1500, 2400.])
    c = fit(size, age, y=y)
    print('rents b, size, age', c, 'pred', (c @ np.array([np.ones(6), size, age])).round(0), 'new 750/5:', c @ [1, 750, 5])
    print('  size only', fit(size, y=y))


def gradient_steps():
    w = b = 0.
    for t in range(3):
        e = w * PX + b - PY
        gw, gb = 2 * (e * PX).mean(), 2 * e.mean()
        print(f'step {t}: w {w:.4f} b {b:.4f} errors {e.round(4)} loss {(e**2).mean():.4f} grad {gw:.4f} {gb:.4f}')
        w, b = w - .1 * gw, b - .1 * gb
    w = b = 0.
    for t in range(1, 1001):
        e = w * PX + b - PY
        w, b = w - .1 * 2 * (e * PX).mean(), b - .1 * 2 * e.mean()
        if t in (100, 300, 1000):
            print('  after', t, round(w, 4), round(b, 4))
    H = 2 * np.array([[(PX**2).mean(), PX.mean()], [PX.mean(), 1]])
    print('  largest stable rate', 2 / np.linalg.eigvalsh(H).max())


def learning_rates():
    """One weight, intercept held at 1/3, loss of the three points."""
    loss = lambda w: ((w * PX + 1 / 3 - PY)**2).mean()
    grad = lambda w: 2 * ((w * PX + 1 / 3 - PY) * PX).mean()
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    grid = np.linspace(-1.2, 4.2, 300)
    for ax, lr, c, name in ((axs[0], .01, SAGE, 'Too small: 0.01'), (axs[1], .06, PLUM, 'About right: 0.06'),
                            (axs[2], .22, ROSE_T, 'Too large: 0.22')):
        ws = [0.]
        for _ in range(6):
            ws.append(ws[-1] - lr * grad(ws[-1]))
        print('lr', lr, np.round(ws, 3), 'loss', np.round([loss(w) for w in ws], 3))
        ax.plot(grid, [loss(w) for w in grid], color=GREY, lw=1.6)
        ax.plot(ws, [loss(w) for w in ws], color=c, marker='o', ms=6, lw=1.3)
        ax.axvline(1.5, color=GREY, lw=.8, ls=':')
        ax.annotate('start', (0, loss(0)), xytext=(-8, -4), ha='right', textcoords='offset points', fontsize=9)
        ax.set_title(name, fontsize=11)
        ax.set(xlabel='weight', xlim=(-1.2, 4.2), ylim=(-1, 32))
    axs[0].set_ylabel('mean squared error')
    save(fig, '18b-learning-rates', 'Six steps with three learning rates')


def scaling():
    rng = np.random.default_rng(1)
    n = 200
    rooms, years = rng.integers(1, 5, n).astype(float), rng.uniform(0, 15, n)
    y = 1000 + 400 * rooms - 30 * years + rng.normal(0, 150, n)
    raw = np.column_stack([rooms, years])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, std, title in ((axs[0], False, 'Raw units'), (axs[1], True, 'Standardized')):
        X = raw - raw.mean(0)          # centered, so the intercept is settled and two weights remain
        if std:
            X = X / X.std(0)
        t = y - y.mean()
        H = 2 * X.T @ X / n
        best = np.linalg.solve(X.T @ X, X.T @ t)
        ev = np.linalg.eigvalsh(H)
        lr = .9 * 2 / ev.max() if not std else .25
        w, path = np.zeros(2), [np.zeros(2)]
        L = lambda w: ((X @ w - t)**2).mean()
        floor, start = L(best), L(np.zeros(2))
        steps = None
        for i in range(1, 2000):
            w = w - lr * 2 * X.T @ (X @ w - t) / n
            path.append(w)
            if steps is None and L(w) - floor < .01 * (start - floor):
                steps = i
        print(title, 'std', raw.std(0).round(2), 'best', best.round(1), 'curvature ratio', ev.max() / ev.min(), 'lr', lr,
              'limit', 2 / ev.max(), 'steps to close 99% of the gap', steps)
        path = np.array(path[:steps + 1])
        gx, gy = np.meshgrid(np.linspace(-700, 1300, 600), np.linspace(best[1] - 600, best[1] + 600, 600))
        D = np.stack([gx - best[0], gy - best[1]], -1)
        Z = np.einsum('...i,ij,...j->...', D, H / 2, D)
        ax.contour(gx, gy, Z, levels=np.geomspace(.01, 4, 7) * (start - floor), colors=VIOLET[1], linewidths=1.1)
        ax.plot(*path.T, color=PLUM, marker='o', ms=3.5, lw=1.3)
        ax.scatter(*best, marker='*', s=170, color=SAGE, zorder=4)
        ax.annotate('start', path[0], xytext=(2, 7), ha='center', textcoords='offset points', fontsize=9.5)
        ax.annotate('lowest loss', best, xytext=(0, 24), textcoords='offset points', fontsize=9.5, color=SAGE_T,
                    ha='center', bbox={'fc': 'white', 'ec': 'none', 'pad': 1})
        ax.set(xlim=(-320, 920), ylim=(best[1] - 380, best[1] + 380))
        ax.set_aspect('equal')
        ax.set_title(f'{title}: {steps} steps', fontsize=11)
        ax.set(xlabel='weight for bedrooms', ylabel='weight for age')
    save(fig, '18b-gradient-descent-and-scaling', 'Gradient descent before and after scaling')


def onehot():
    hood = np.array(list('DDRRHH'))
    y = np.array([2300, 2500, 1900, 1900, 1500, 1700.])
    R, H, D = [(hood == k).astype(float) for k in 'RHD']
    print('one-hot, downtown dropped: b, riverside, hillside', fit(R, H, y=y).round(3))
    full = np.column_stack([np.ones(6), D, R, H])
    print('  rank of four columns', np.linalg.matrix_rank(full))


def energy():
    rng = np.random.default_rng(4)
    temp = rng.uniform(-5, 35, 80)
    kwh = 10 + .05 * (temp - 16)**2 + rng.normal(0, 2, 80)
    line, curve = fit(temp, y=kwh), fit(temp, temp**2, y=kwh)
    rm = lambda p: np.sqrt(((kwh - p)**2).mean())
    print('energy line', line, 'rmse', rm(line[0] + line[1] * temp))
    print('energy curve', curve, 'rmse', rm(curve[0] + curve[1] * temp + curve[2] * temp**2),
          'lowest at', -curve[1] / 2 / curve[2])
    fig, axs = plt.subplots(figsize=(7.6, 4.3))
    g = np.linspace(-5, 35, 200)
    axs.scatter(temp, kwh, color=GREY, s=20)
    axs.plot(g, line[0] + line[1] * g, color=ROSE, lw=2.2)
    axs.plot(g, curve[0] + curve[1] * g + curve[2] * g**2, color=PLUM, lw=2.4)
    axs.text(9, 18.3, 'temperature only', color=ROSE_T)
    axs.text(15, 4.9, 'temperature and its square', color=PLUM, ha='center')
    axs.set(xlabel='outdoor temperature, °C', ylabel='electricity use, kWh per day', ylim=(3.5, None))
    save(fig, '18b-a-squared-feature', 'Two linear fits to daily electricity use')
    return temp, kwh


@np.errstate(all='ignore')   # some BLAS builds raise spurious warnings in matmul
def metrics():
    y = np.array([20, 25, 30, 35, 40.])
    for name, e in (('steady', [4, -4, 4, -4, 4]), ('one big', [1, -1, 1, -1, 16])):
        e = np.array(e, float)
        print(name, 'MAE', np.abs(e).mean(), 'RMSE', np.sqrt((e**2).mean()), 'R2', 1 - (e**2).sum() / ((y - y.mean())**2).sum())
    for sd in (500, 150):
        print('RMSE 120, label sd', sd, 'R2', 1 - (120 / sd)**2)
    rng = np.random.default_rng(0)
    n = 30
    x = rng.uniform(0, 1, (2030, 21))
    y = 2 * x[:, 0] + rng.normal(0, .5, 2030)
    for d in (1, 21):
        c = fit(*x[:n, :d].T, y=y[:n])
        r2 = lambda s: 1 - ((y[s] - c[0] - x[s][:, :d] @ c[1:])**2).sum() / ((y[s] - y[s].mean())**2).sum()
        print(f'{d - 1} noise features: train R2 {r2(slice(0, n)):.2f} test R2 {r2(slice(n, None)):.2f}')


def residual_plots(temp, kwh):
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9))
    c = fit(temp, y=kwh)
    p = c[0] + c[1] * temp
    axs[0].scatter(temp, kwh - p, color=PLUM, s=20)
    axs[0].set_xlabel('temperature, °C')
    axs[0].set_title('Curve', fontsize=11)
    size = rng.uniform(400, 1600, 90)
    rent = 300 + 2 * size + rng.normal(0, 1, 90) * .22 * (size - 330)
    c = fit(size, y=rent)
    axs[1].scatter(c[0] + c[1] * size, rent - c[0] - c[1] * size, color=PLUM, s=20)
    axs[1].set_xlabel('predicted rent, dollars')
    axs[1].set_title('Funnel', fontsize=11)
    size = rng.uniform(400, 1000, 25)
    rent = 300 + 2 * size + rng.normal(0, 90, 25)
    clean = fit(size, y=rent)
    size, rent = np.append(size, 980), np.append(rent, 226)     # $2,260 typed without its last digit
    c = fit(size, y=rent)
    res = rent - c[0] - c[1] * size
    print('outlier: slope without', clean[1], 'with', c[1], 'residual', res[-1],
          'typical size of other residuals', np.abs(res[:-1]).mean())
    axs[2].scatter(c[0] + c[1] * size[:-1], res[:-1], color=PLUM, s=20)
    axs[2].scatter(c[0] + c[1] * size[-1], res[-1], color=ROSE_T, s=38, marker='D')
    axs[2].set_xlabel('predicted rent, dollars')
    axs[2].set_title('Outlier', fontsize=11)
    axs[0].set_ylabel('residual, kWh per day')
    axs[1].set_ylabel('residual, dollars')
    axs[2].set_ylabel('residual, dollars')
    for ax in axs:
        ax.axhline(0, color=INK, lw=1)
    save(fig, '18b-residual-patterns', 'Three patterns in residual plots')


def coefficients():
    rng = np.random.default_rng(2)
    n = 60
    size = rng.normal(900, 200, n)
    rooms = size / 200 + rng.normal(0, .25, n)
    rent = 300 + 2 * size + rng.normal(0, 200, n)
    print('correlation of size and rooms', np.corrcoef(size, rooms)[0, 1])
    boot = []
    for s in range(1000):
        i = rng.integers(0, n, n)
        c, one = fit(size[i], rooms[i], y=rent[i]), fit(size[i], y=rent[i])
        boot.append([c[1], c[2], c @ [1, 900, 4.5], one[1]])
    print('  5th-95th pct: size, rooms, prediction at 900/4.5, size alone\n', np.percentile(boot, [5, 95], axis=0).round(2))

    days = 365
    temp = 16 + 10 * np.sin(np.arange(days) * 2 * np.pi / days) + rng.normal(0, 3, days)
    cones = 50 + 10 * temp + rng.normal(0, 40, days)
    accidents = 1 + .3 * temp + rng.normal(0, 1.5, days)
    a, b = fit(cones, y=accidents), fit(cones, temp, y=accidents)
    print('ice cream alone, per 100 cones', a[1] * 100, '| with temperature', b[1] * 100, 'temperature', b[2],
          'corr', np.corrcoef(cones, accidents)[0, 1])


if __name__ == '__main__':
    three_points()
    rents()
    gradient_steps()
    learning_rates()
    scaling()
    onehot()
    data = energy()
    metrics()
    residual_plots(*data)
    coefficients()
