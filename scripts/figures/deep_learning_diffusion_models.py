"""Figures for Deep Learning Fundamentals, chapter 17 (Diffusion Models)."""
from deep_learning_style import *

T = 200
beta = torch.linspace(1e-4, .05, T); abar = torch.cumprod(1 - beta, 0)


def moons(n, seed=None):
    from sklearn.datasets import make_moons
    x, y = make_moons(n, noise=.05, random_state=seed); return torch.tensor((x - [.5, .25]) * 1.6, dtype=torch.float32), torch.tensor(y)


class Eps(nn.Module):
    def __init__(self, w=128): super().__init__(); self.c = nn.Embedding(3, 16); self.f = nn.Sequential(nn.Linear(2 + 16 + 16, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, x, t, c): a = t[:, None] / T * torch.pi * 2 ** torch.arange(8) / 2; return self.f(torch.cat([x, a.sin(), a.cos(), self.c(c)], 1))


def train(steps=6000):
    torch.manual_seed(0); X, Y = moons(8000, 0); m = Eps(); opt = torch.optim.Adam(m.parameters(), 2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); L = []
    for _ in range(steps):
        i = torch.randint(8000, (256,)); t = torch.randint(T, (256,)); c = torch.where(torch.rand(256) < .15, 2, Y[i]); e = torch.randn(256, 2); a = abar[t][:, None]; loss = ((m(a.sqrt() * X[i] + (1 - a).sqrt() * e, t, c) - e) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); L.append(loss.item())
    print('loss first 50, last 500', np.mean(L[:50]).round(3), np.mean(L[-500:]).round(3)); return m


@torch.no_grad()
def ddpm(m, n, c=2, w=0., keep=()):
    x = torch.randn(n, 2); out = {T: x.clone()}; cc = torch.full((n,), c); u = torch.full((n,), 2)
    for t in reversed(range(T)):
        tt = torch.full((n,), t); e = m(x, tt, cc)
        if w: e = m(x, tt, u) + w * (e - m(x, tt, u))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * e) / (1 - beta[t]).sqrt() + (beta[t].sqrt() * torch.randn(n, 2) if t else 0)
        if t in keep: out[t] = x.clone()
    return x, out


@torch.no_grad()
def ddim(m, n, k):
    x = torch.randn(n, 2); ts = torch.linspace(T - 1, 0, k).round().long()
    for j, t in enumerate(ts):
        e = m(x, torch.full((n,), int(t)), torch.full((n,), 2)); x0 = (x - (1 - abar[t]).sqrt() * e) / abar[t].sqrt(); a = abar[ts[j + 1]] if j + 1 < k else torch.tensor(1.); x = a.sqrt() * x0 + (1 - a).sqrt() * e
    return x


def dist(x, R): return torch.cdist(x, R).min(1).values.median().item()


def main():
    for t in (1, 50, 100, 150, 200): print('t', t, 'signal %.3f noise %.3f' % (abar[t - 1].sqrt(), (1 - abar[t - 1]).sqrt()))
    X, Y = moons(2000, 1); m = train(); torch.manual_seed(1); ks = (100, 50, 20); x, o = ddpm(m, 2000, keep=ks); o[0] = x; fig, axs = plt.subplots(2, 5, figsize=(12, 6)); e = torch.randn(2000, 2)
    for ax, t in zip(axs[0], (0, 20, 50, 100, 200)): a = abar[t - 1] if t else torch.tensor(1.); p = a.sqrt() * X + (1 - a).sqrt() * e; ax.scatter(*p.T, s=3, color=SAGE, alpha=.4); ax.set_title(f'step {t}', fontsize=10.5)
    for ax, t in zip(axs[1], (200, 100, 50, 20, 0)): ax.scatter(*o[t].T, s=3, color=PLUM, alpha=.4); ax.set_title(f'step {t}', fontsize=10.5)
    for ax in axs.flat: ax.set(xlim=(-3.2, 3.2), ylim=(-3.2, 3.2), xticks=[], yticks=[]); ax.set_aspect('equal')
    axs[0, 0].set_ylabel('adding noise', color=SAGE_T, fontsize=11); axs[1, 0].set_ylabel('generating', color=PLUM, fontsize=11); save(fig, '20q-noising-and-generating', 'Adding noise to data and generating from noise')
    R = moons(8000, 2)[0]; print('median distance to real points: real', dist(X, R), 'DDPM 200', dist(x, R))
    for k in (2, 5, 10, 20, 50): torch.manual_seed(2); print('DDIM steps', k, 'distance %.3f' % dist(ddim(m, 2000, k), R))
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.9))
    for ax, w in zip(axs, (0, 1, 4)):
        torch.manual_seed(3); s, _ = ddpm(m, 1000, c=0 if w else 2, w=float(w)); d0, d1 = (torch.cdist(s, X[Y == c]).min(1).values for c in (0, 1)); print('guidance', w, 'share on moon 0: %.3f' % (d0 < d1).float().mean(), 'spread (std)', s.std(0).numpy().round(2), 'distance to moon 0 %.3f' % d0.median())
        ax.scatter(*X.T, s=3, color=GREY, alpha=.25); ax.scatter(*s.T, s=4, color=PLUM, alpha=.5); ax.set_title(('no class given' if not w else f'guidance scale {w}'), fontsize=11); ax.set(xlim=(-3.2, 3.2), ylim=(-2.4, 2.4), xticks=[], yticks=[]); ax.set_aspect('equal')
    save(fig, '20q-guidance', 'Samples for the upper crescent at three guidance scales')


if __name__ == '__main__': main()
