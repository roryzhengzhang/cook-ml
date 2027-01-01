"""Figures for Deep Learning Fundamentals, chapter 18 (Robustness and Interpretability)."""
from deep_learning_style import *


def cnn(): return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(1024, 64), nn.ReLU(), nn.Linear(64, 10))


def attack(m, x, y, eps, k=1):
    """k = 1 is the fast gradient sign method, more steps give projected gradient descent."""
    a = x.clone(); step = eps if k == 1 else 2.5 * eps / k
    for _ in range(k): a.requires_grad_(); g, = torch.autograd.grad(CE(m(a), y), a); a = (x + (a.detach() + step * g.sign() - x).clamp(-eps, eps)).clamp(0, 1)
    return a


def adv(robust, seed):
    X, y = digits(); X = X[:, None]; torch.manual_seed(seed); m = cnn(); opt = torch.optim.Adam(m.parameters(), 1e-3); Xe, ye = X[1200:], y[1200:]
    for _ in range(1000):
        i = torch.randint(1200, (64,)); xb = attack(m, X[i], y[i], .15, 5) if robust else X[i]; opt.zero_grad(); CE(m(xb), y[i]).backward(); opt.step()
    E = (0, .05, .1, .15, .2, .3); torch.manual_seed(9)
    r = [(accuracy(m(attack(m, Xe, ye, e, 20) if e else Xe).detach(), ye), accuracy(m((Xe + e * torch.sign(torch.randn_like(Xe))).clamp(0, 1)).detach(), ye)) for e in E]
    return r, m.state_dict()


def adversarial():
    E = (0, .05, .1, .15, .2, .3); R = run_jobs([(adv, (k, s)) for k in (False, True) for s in range(4)], 8); P = np.array([r[0] for r in R]).reshape(2, 4, 6, 2).mean(1); print('standard: attacked', P[0, :, 0].round(3), 'random signs', P[0, :, 1].round(3)); print('adversarially trained: attacked', P[1, :, 0].round(3))
    X, y = digits(); m = cnn(); m.load_state_dict(R[0][1]); x = X[1200:, None]; t = y[1200:]; a = attack(m, x, t, .15, 20); p0, p1 = (torch.softmax(m(v), 1).detach() for v in (x, a)); j = next(i for i in range(len(x)) if p0[i, t[i]] > .99 and p1[i].max() > .9 and p1[i].argmax() != t[i]); print('example', t[j].item(), p0[j].max().item(), '->', p1[j].argmax().item(), p1[j].max().item())
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.7])); d = (a - x)[j, 0]
    for ax, im, c, lim, s in ((axs[0], x[j, 0], 'Purples', (0, 1), f'Original\nread as {t[j]}, {100 * p0[j].max():.0f}%'), (axs[1], d, 'PRGn_r', (-.3, .3), 'Change, at most\n0.15 per pixel'), (axs[2], a[j, 0], 'Purples', (0, 1), f'Changed image\nread as {p1[j].argmax()}, {100 * p1[j].max():.0f}%')): ax.imshow(im, cmap=c, vmin=lim[0], vmax=lim[1]); ax.set_title(s, fontsize=10.5); ax.set(xticks=[], yticks=[])
    for v, c, n in ((P[0, :, 1], GREY, 'standard, random changes'), (P[1, :, 0], SAGE, 'adversarially trained, attacked'), (P[0, :, 0], PLUM, 'standard, attacked')): axs[3].plot(E, 100 * v, '-o', color=c, lw=2, label=n)
    axs[3].set(xlabel='largest change per pixel', ylabel='accuracy (%)', ylim=(-3, 150), yticks=range(0, 101, 20)); axs[3].legend(frameon=False, fontsize=9, loc='upper right'); save(fig, '20r-adversarial-digits', 'Adversarial changes to handwritten digits')


def cal(seed):
    X, y = digits(); X = X.flatten(1); g = torch.Generator().manual_seed(7); X = X + .45 * torch.randn(X.shape, generator=g); P, L = [], []
    for k in range(5):
        torch.manual_seed(10 * seed + k); m = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10)); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(1500): i = torch.randint(600, (64,)); opt.zero_grad(); CE(m(X[i]), y[i]).backward(); opt.step()
        with torch.no_grad(): L.append(m(X[600:]))
    yv, ye = y[600:1000], y[1000:]; z = L[0]; Ts = np.linspace(.5, 6, 111); Tb = Ts[np.argmin([CE(z[:400] / t, yv).item() for t in Ts])]
    return z[400:].numpy(), float(Tb), torch.stack([torch.softmax(l[400:], 1) for l in L]).mean(0).numpy(), ye.numpy()


def ece(p, y, n=10): c, h = p.max(1), p.argmax(1) == y; b = np.minimum((c * n).astype(int), n - 1); return sum(abs(c[b == k].mean() - h[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any()), [(c[b == k].mean(), h[b == k].mean(), (b == k).sum()) for k in range(n) if (b == k).sum() >= 15]


def calibration():
    R = run_jobs([(cal, (s,)) for s in range(6)], 6); S = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True); Y = np.concatenate([r[3] for r in R]); nll = lambda p: -np.log(p[np.arange(len(Y)), Y]).mean()
    sets = (('one network', np.concatenate([S(r[0]) for r in R]), ROSE_T), ('after temperature scaling', np.concatenate([S(r[0] / r[1]) for r in R]), PLUM), ('ensemble of five', np.concatenate([r[2] for r in R]), SAGE)); print('temperatures', [round(r[1], 2) for r in R]); fig, ax = plt.subplots(figsize=(6.4, 4.9)); ax.plot([.2, 1], [.2, 1], color=GREY, ls='--')
    for n, p, c in sets: e, b = ece(p, Y); print(n, 'accuracy %.3f' % (p.argmax(1) == Y).mean(), 'mean confidence %.3f' % p.max(1).mean(), 'ECE %.3f' % e, 'NLL %.3f' % nll(p)); ax.plot([v[0] for v in b], [v[1] for v in b], '-o', color=c, lw=2, label=n)
    ax.text(.4, .44, 'perfectly calibrated', rotation=38, color=MUTED, ha='center', fontsize=9.5); ax.set(xlabel='confidence', ylabel='share correct', xlim=(.2, 1.02), ylim=(.1, 1.03)); ax.legend(frameon=False, loc='upper left'); save(fig, '20r-calibration', 'Confidence and accuracy on noisy digits')


def shortcut(seed):
    """In training, one corner pixel gives the label away: bright for digits 5 to 9."""
    X, y = digits(); X = X[:, None].clone(); b = (y >= 5).long(); torch.manual_seed(seed); C = X.clone(); C[:, 0, 0, 0] = b.float(); F = X.clone(); F[:, 0, 0, 0] = 1 - b.float(); N = X.clone(); N[:, 0, 0, 0] = (torch.rand(len(X)) < .5).float(); m = nn.Sequential(*cnn()[:-1], nn.Linear(64, 2)); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(400): i = torch.randint(1200, (64,)); opt.zero_grad(); CE(m(C[i]), b[i]).backward(); opt.step()
    x = C[1200:].clone().requires_grad_(); z = m(x); (z[:, 1] - z[:, 0]).sum().backward(); return [accuracy(m(v[1200:]).detach(), b[1200:]) for v in (C, N, F)], x.grad[:, 0].abs().mean(0).numpy()


def shortcuts():
    R = run_jobs([(shortcut, (s,)) for s in range(6)], 6); print('shortcut: same corner, random corner, reversed corner', np.mean([r[0] for r in R], 0).round(3)); G = np.mean([r[1] for r in R], 0); print('corner gradient', G[0, 0].round(2), 'average of others', ((G.sum() - G[0, 0]) / 63).round(2)); X, y = digits(); j = 1200 + int((y[1200:] == 7).nonzero()[0]); x = X[j].clone(); x[0, 0] = 1
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.9)); axs[0].imshow(x, cmap='Purples', vmin=0, vmax=1); axs[0].set_title('A 7 with the corner mark', fontsize=11); from matplotlib.colors import LinearSegmentedColormap; im = axs[1].imshow(G, cmap=LinearSegmentedColormap.from_list('v', VIOLET), vmin=0); axs[1].set_title('Average gradient size per pixel', fontsize=11); fig.colorbar(im, ax=axs[1], fraction=.046)
    for ax in axs: ax.set(xticks=[], yticks=[])
    save(fig, '20r-shortcut-saliency', 'Saliency of a classifier that learned a shortcut')


if __name__ == '__main__': adversarial(); calibration(); shortcuts()
