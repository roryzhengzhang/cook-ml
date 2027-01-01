"""Figures for Deep Learning Fundamentals, chapter 13 (Transfer Learning)."""
from deep_learning_style import *


def body():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 64), nn.ReLU())


def fit(m, params, X, y, steps, batch=32):
    opt = torch.optim.Adam(params)
    for _ in range(steps):
        i = torch.randint(len(X), (batch,)); opt.zero_grad(); CE(m(X[i]), y[i]).backward(); opt.step()


def run(seed):
    """Pretrain on digits 0 to 4, then learn 5 to 9 from a few labels per class."""
    X, y = digits(); X = X[:, None]; torch.manual_seed(seed); old, new = y < 5, y >= 5
    Xo, yo, Xn, yn = X[old], y[old], X[new], y[new] - 5; No = 700; base = body(); ho = nn.Linear(64, 5); m = nn.Sequential(base, ho)
    fit(m, [dict(params=m.parameters(), lr=1e-3)], Xo[:No], yo[:No], 600); state = {k: v.clone() for k, v in base.state_dict().items()}
    with torch.no_grad(): before = accuracy(m(Xo[No:]), yo[No:])
    pool, Xe, ye = torch.arange(500), Xn[500:], yn[500:]; out = []
    for k in (1, 2, 5, 10, 50):
        idx = torch.cat([pool[yn[:500] == c][torch.randperm(int((yn[:500] == c).sum()))[:k]] for c in range(5)]); row = []
        for mode in ('scratch', 'frozen', 'tuned'):
            b = body(); h = nn.Linear(64, 5)
            if mode != 'scratch': b.load_state_dict(state)
            P = [dict(params=h.parameters(), lr=3e-3)] if mode == 'frozen' else [dict(params=h.parameters(), lr=3e-3 if mode == 'tuned' else 1e-3), dict(params=b.parameters(), lr=3e-4 if mode == 'tuned' else 1e-3)]
            q = nn.Sequential(b, h); fit(q, P, Xn[idx], yn[idx], 300)
            with torch.no_grad():
                row.append(accuracy(q(Xe), ye))
                if mode == 'tuned' and k == 50: after = accuracy(ho(b(Xo[No:])), yo[No:])
        out.append(row)
    return out, before, after


def noisy(x, invert):
    """The same digits from a noisy scanner, or with light ink on a dark page."""
    return (1 - x if invert else x) + .35 * torch.randn_like(x)


def shifted(invert, seed):
    """Pretrain on clean digits, then learn all ten classes on noisy or noisy and inverted ones."""
    X, y = digits(); X = X[:, None]; torch.manual_seed(seed); Xs, ys = X[:900], y[:900]; Xt, yt = noisy(X[900:1300], invert), y[900:1300]; Xe, ye = noisy(X[1300:], invert), y[1300:]
    base = body(); m = nn.Sequential(base, nn.Linear(64, 10)); norm = lambda v: (v - v.mean()) / v.std()
    Xs, Xt, Xe = norm(Xs), norm(Xt), norm(Xe); fit(m, [dict(params=m.parameters(), lr=1e-3)], Xs, ys, 800); state = {k: v.clone() for k, v in base.state_dict().items()}; out = []
    with torch.no_grad(): zero = accuracy(m(Xe), ye)
    for k in (1, 2, 5, 10, 30):
        idx = torch.cat([(yt == c).nonzero()[:, 0][torch.randperm(int((yt == c).sum()))[:k]] for c in range(10)]); row = []
        for mode in ('scratch', 'frozen', 'tuned'):
            b = body(); h = nn.Linear(64, 10)
            if mode != 'scratch': b.load_state_dict(state)
            P = [dict(params=h.parameters(), lr=3e-3)] if mode == 'frozen' else [dict(params=h.parameters(), lr=3e-3 if mode == 'tuned' else 1e-3), dict(params=b.parameters(), lr=3e-4 if mode == 'tuned' else 1e-3)]
            q = nn.Sequential(b, h); fit(q, P, Xt[idx], yt[idx], 300)
            with torch.no_grad(): row.append(accuracy(q(Xe), ye))
        out.append(row)
    return out, zero


if __name__ == '__main__':
    S = 10; R = run_jobs([(shifted, (v, s)) for v in (False, True) for s in range(S)] + [(run, (s,)) for s in range(S)], 8); Ka, Kb = (1, 2, 5, 10, 30), (1, 2, 5, 10, 50)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, r, K, t in zip(axs, (R[:S], R[S:2 * S], R[2 * S:]), (Ka, Ka, Kb), ('Same digits, noisy scanner', 'Same digits, noisy and inverted', 'Different digits')):
        A = np.array([v[0] for v in r]); print(t)
        for j, (n, c) in enumerate((('from scratch', GREY), ('frozen features, new head', SAGE), ('fine-tuned', PLUM))):
            v = 100 * A[:, :, j]; ax.plot(range(5), v.mean(0), '-o', color=c, lw=2, label=n); ax.fill_between(range(5), v.min(0), v.max(0), color=c, alpha=.1, lw=0); print('  ', n, {k: round(float(x), 1) for k, x in zip(K, v.mean(0))})
        ax.set_xticks(range(5), K); ax.set(title=t, xlabel='labeled images per class')
    print('pretrained model used directly: noisy', np.mean([v[1] for v in R[:S]]).round(3), 'inverted', np.mean([v[1] for v in R[S:2 * S]]).round(3)); print('old digits before and after', np.mean([v[1] for v in R[2 * S:]]).round(3), np.mean([v[2] for v in R[2 * S:]]).round(3))
    axs[0].set_ylabel('test accuracy (%)'); axs[2].legend(frameon=False, loc='lower right'); save(fig, '20m-transfer-by-label-count', 'Learning a new task with and without pretraining')
