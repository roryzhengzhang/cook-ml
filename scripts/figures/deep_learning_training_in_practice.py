"""Figures for Deep Learning Fundamentals, chapter 6 (Training in Practice)."""
from deep_learning_style import *


def mlp(drop=0., bn=False):
    return nn.Sequential(nn.Linear(64, 128), nn.BatchNorm1d(128) if bn else nn.Identity(), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 10))


def initial_loss():
    X, y = digits(); torch.manual_seed(0); m = mlp()
    print('ln 10 =', np.log(10), 'initial loss', CE(m(X.flatten(1)), y).item())
    m[-1].weight.data *= 30
    print('initial loss with a badly scaled last layer', CE(m(X.flatten(1)), y).item())


def range_test():
    X, y = digits(); X = X.flatten(1); torch.manual_seed(0); m = mlp(); opt = torch.optim.SGD(m.parameters(), 1e-3, momentum=.9)
    lrs = np.logspace(-3, 1.3, 300); out = []
    for lr in lrs:
        opt.param_groups[0]['lr'] = lr; i = torch.randint(1200, (64,)); loss = CE(m(X[i]), y[i]); out.append(loss.item())
        opt.zero_grad(); loss.backward(); opt.step()
    sm = np.convolve(out, np.ones(9) / 9, 'same'); ok = slice(4, -4)
    print('lowest smoothed loss at lr', lrs[ok][np.nanargmin(sm[ok])], np.nanmin(sm[ok]))
    return lrs[ok], sm[ok]


def curve(kind, seed=0):
    X, y = digits(); X = X.flatten(1); torch.manual_seed(seed)
    n = 100 if kind == 'overfit' else 1200
    lr = {'high': 3., 'low': .001, 'overfit': .1, 'good': .1}[kind]; steps = 1500 if kind == 'overfit' else 600
    m = mlp(); opt = torch.optim.SGD(m.parameters(), lr, momentum=.9); a, b = [], []
    y = y.clone(); g = torch.Generator().manual_seed(1)
    if kind == 'overfit':                              # a few wrong labels make the overfitting visible
        k = torch.randperm(100, generator=g)[:15]; y[k] = torch.randint(10, (15,), generator=g)
    for t in range(steps):
        if t % 10 == 0:
            with torch.no_grad():
                a.append(CE(m(X[:n]), y[:n]).item()); b.append(CE(m(X[1200:]), y[1200:]).item())
        i = torch.randint(n, (64,)); opt.zero_grad(); CE(m(X[i]), y[i]).backward(); opt.step()
    return np.arange(0, steps, 10), np.array(a), np.array(b)


def curves():
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.6))
    for ax, k, t in zip(axs, ('good', 'high', 'low', 'overfit'), ('Healthy', 'Learning rate too high', 'Learning rate too low', 'Overfitting')):
        s, a, b = curve(k); ax.plot(s, a, color=SAGE, lw=2, label='training'); ax.plot(s, b, color=PLUM, lw=2, label='validation')
        ax.set(title=t, xlabel='step', ylim=(-.1, 4 if k == 'high' else 2.6)); print(k, 'final train, val', a[-1].round(3), b[-1].round(3), 'val min', b.min().round(3))
    axs[0].set_ylabel('loss'); axs[0].legend(frameon=False)
    save(fig, '20f-loss-curve-shapes', 'Four loss curves from the same small network')
    lrs, sm = range_test()
    fig, ax = plt.subplots(figsize=(8, 3.9)); ax.semilogx(lrs, np.minimum(sm, 6), color=PLUM, lw=2)
    ax.axvspan(.02, .2, color=SAGE, alpha=.15, lw=0); ax.text(.063, 3.1, 'reasonable\nstarting values', ha='center', color=SAGE_T)
    ax.set(xlabel='learning rate, raised a little every step', ylabel='training loss', ylim=(0, 5))
    save(fig, '20f-learning-rate-range-test', 'Learning rate range test')


def bug(kind, seed):
    X, y = digits(); X = X.flatten(1); torch.manual_seed(seed); m = mlp(.5, bn=True); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Xt, yt = X[:1200], y[:1200]
    for t in range(400):
        i = torch.randint(1200, (64,)); out = m(Xt[i]); yb = yt[i]
        if kind == 'double softmax': out = torch.softmax(out, 1)
        if kind == 'labels misaligned': yb = yt[i.sort().values]
        loss = CE(out, yb)
        if kind != 'no zero_grad': opt.zero_grad()
        loss.backward(); opt.step()
    m.eval()
    Xe = X[1200:] * (16 if kind == 'test data not rescaled' else 1)
    if kind == 'left in training mode': m.train()
    with torch.no_grad(): return accuracy(m(Xe), y[1200:])


if __name__ == '__main__':
    initial_loss(); curves()
    ks = ['correct', 'double softmax', 'no zero_grad', 'labels misaligned', 'left in training mode', 'test data not rescaled']
    r = np.array(run_jobs([(bug, (k, s)) for k in ks for s in range(6)])).reshape(len(ks), 6)
    for k, v in zip(ks, r): print(f'{k:24s} {v.mean():.3f}')
