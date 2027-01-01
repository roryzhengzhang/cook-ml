"""Figures for Deep Learning Fundamentals, chapter 16 (Generative Adversarial Networks)."""
from deep_learning_style import *

C = torch.tensor([[2 * np.cos(a), 2 * np.sin(a)] for a in np.arange(8) * np.pi / 4], dtype=torch.float32)


def real(n): return C[torch.randint(8, (n,))] + .08 * torch.randn(n, 2)


def mlp(a, b, w=128): return nn.Sequential(nn.Linear(a, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, b))


def run(kind, seed, steps=6000):
    torch.manual_seed(seed); G, D = mlp(8, 2), mlp(2, 1); og = torch.optim.Adam(G.parameters(), 1e-3, betas=(.5, .9)); od = torch.optim.Adam(D.parameters(), 1e-3, betas=(.5, .9)); S = nn.functional.softplus; snaps, hist = [], []
    for t in range(steps + 1):
        if t in (0, 1000, 2000, 4000, 6000):
            with torch.no_grad(): s = G(torch.randn(2000, 8)); snaps.append(s.numpy())
            d = torch.cdist(s, C); near = d.min(1); hist.append((int((torch.bincount(near.indices[near.values < .3], minlength=8) > 20).sum()), (near.values < .3).float().mean().item()))
        x, f = real(128), G(torch.randn(128, 8)).detach(); ld = S(-D(x)).mean() + S(D(f)).mean()
        if kind != 'collapse': x.requires_grad_(); g, = torch.autograd.grad(D(x).sum(), x, create_graph=True); ld = ld + .1 / 2 * g.pow(2).sum(1).mean()
        od.zero_grad(); ld.backward(); od.step(); lg = S(-D(G(torch.randn(128, 8)))).mean(); og.zero_grad(); lg.backward(); og.step()
    return snaps, hist


def modes():
    R = run_jobs([(run, (k, s)) for k in ('collapse', 'penalty') for s in range(4)], 8)
    for i, r in enumerate(R): print('plain' if i < 4 else 'gradient penalty', 'seed', i % 4, '(modes, share near a mode) at 0,1000,2000,4000,6000:', [(a, round(b, 2)) for a, b in r[1]])
    fig, axs = plt.subplots(2, 4, figsize=(11, 6.6)); torch.manual_seed(0); x = real(800)
    for row, r, n in zip(axs, (R[3], R[7]), ('Plain GAN', 'With gradient penalty')):
        for ax, j, t in zip(row, (1, 2, 3, 4), (1000, 2000, 4000, 6000)): ax.scatter(*x.T, s=4, color=GREY, alpha=.4); ax.scatter(*r[0][j][:600].T, s=5, color=PLUM, alpha=.5); ax.set(xlim=(-3, 3), ylim=(-3, 3), xticks=[], yticks=[]); ax.set_aspect('equal'); ax.set_title(f'step {t:,}', fontsize=10.5)
        row[0].set_ylabel(n, color=INK, fontsize=11)
    fig.subplots_adjust(hspace=.3)
    save(fig, '20p-mode-coverage', 'Generated points (plum) and real points (grey)')


def losses():
    p = np.linspace(.001, .999, 600); fig, ax = plt.subplots(figsize=(7.6, 4)); ax.plot(p, np.log(1 - p), color=SAGE, lw=2.2, label=r'original, $\log(1-D(G(z)))$'); ax.plot(p, -np.log(p), color=PLUM, lw=2.2, label=r'non-saturating, $-\log D(G(z))$'); ax.set(xlabel='score the discriminator gives a fake, $D(G(z))$', ylabel="generator's loss", ylim=(-5, 6)); ax.legend(frameon=False)
    print('slopes wrt logit at D=.01: original', -.01, 'nonsaturating', -(1 - .01)); save(fig, '20p-generator-losses', 'Two losses for the generator')


if __name__ == '__main__':
    losses(); modes(); print('optimal D where data density .6 and generator .2:', .6 / .8, ' loss at balance', 2 * np.log(2))
