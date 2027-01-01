"""Figures for Deep Learning Fundamentals, chapter 14 (Self-Supervised Learning)."""
from deep_learning_regularization import jitter
from deep_learning_style import *


def enc():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 128), nn.ReLU())


def view(x):
    x = jitter(x); return (x * (.7 + .6 * torch.rand(len(x), 1, 1, 1)) + .08 * torch.randn_like(x))


def nce(a, b, tau):
    z = nn.functional.normalize(torch.cat([a, b]), dim=1); s = z @ z.T / tau; s.fill_diagonal_(-1e9); n = len(a); return CE(s, torch.cat([torch.arange(n) + n, torch.arange(n)]))


def probe(H, y, He, ye, idx):
    m, s = H.mean(0), H.std(0) + 1e-3; H, He = (H - m) / s, (He - m) / s; l = nn.Linear(H.shape[1], 10); opt = torch.optim.Adam(l.parameters(), .01, weight_decay=1e-2)
    for _ in range(200): opt.zero_grad(); CE(l(H[idx]), y[idx]).backward(); opt.step()
    with torch.no_grad(): return accuracy(l(He), ye)


def run(seed):
    X, y = digits(); X = X[:, None]; Xt, yt, Xe, ye = X[:1200], y[:1200], X[1200:], y[1200:]; torch.manual_seed(seed); f = enc(); rand = enc(); g = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32)); opt = torch.optim.Adam([*f.parameters(), *g.parameters()], 1e-3)
    for _ in range(1000):
        x = Xt[torch.randperm(1200)[:128]]; opt.zero_grad(); nce(g(f(view(x))), g(f(view(x))), .2).backward(); opt.step()
    out = []
    with torch.no_grad(): feats = [(Xt.flatten(1), Xe.flatten(1)), (rand(Xt), rand(Xe)), (f(Xt), f(Xe))]
    for k in (1, 2, 5, 10, 50):
        idx = torch.cat([(yt == c).nonzero()[:, 0][torch.randperm(int((yt == c).sum()))[:k]] for c in range(10)]); row = [probe(a, yt, b, ye, idx) for a, b in feats]
        m = nn.Sequential(enc(), nn.Linear(128, 10)); o = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(800): i = idx[torch.randint(len(idx), (64,))]; o.zero_grad(); CE(m(view(Xt[i])), yt[i]).backward(); o.step()
        with torch.no_grad(): row.append(accuracy(m(Xe), ye))
        out.append(row)
    return out


def worked():
    s = np.array([.9, .5, .1, -.2])
    for t in (1., .2, .05): p = np.exp(s / t); p /= p.sum(); print('tau', t, 'probabilities', p.round(4), 'loss %.4f' % -np.log(p[0]))


if __name__ == '__main__':
    worked(); print('chance loss with 255 negatives', np.log(255)); A = np.array(run_jobs([(run, (s,)) for s in range(8)], 8)); K = (1, 2, 5, 10, 50); fig, ax = plt.subplots(figsize=(8, 4.4))
    for j, (n, c) in enumerate((('raw pixels, linear classifier', GREY), ('untrained network, linear classifier', CYAN_T), ('contrastive features, linear classifier', PLUM), ('network trained on labels only', SAGE))):
        v = 100 * A[:, :, j]; ax.plot(range(5), v.mean(0), '-o', color=c, lw=2, label=n); print(n, dict(zip(K, v.mean(0).round(1))))
    ax.set_xticks(range(5), K); ax.set(xlabel='labeled images per digit', ylabel='test accuracy (%)'); ax.legend(frameon=False, loc='lower right'); save(fig, '20n-accuracy-by-label-count', 'Accuracy with few labels, with and without contrastive pretraining')
