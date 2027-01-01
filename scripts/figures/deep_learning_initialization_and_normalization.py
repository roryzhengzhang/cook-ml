"""Figures for Deep Learning Fundamentals, chapter 4 (Initialization and Normalization)."""
from deep_learning_style import *


def signal():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    X = torch.randn(500, 256)
    for ax, act, name, scales in ((axs[0], torch.tanh, 'Tanh', ((.5, SAGE), (1., PLUM), (2., ROSE_T))), (axs[1], torch.relu, 'ReLU', ((1., SAGE), (2., PLUM), (3., ROSE_T)))):
        for v, c in scales:
            torch.manual_seed(0); h = X; out = []
            for _ in range(30):
                h = act(h @ (torch.randn(256, 256) * (v / 256) ** .5)); out.append(h.pow(2).mean().sqrt().item())
            ax.semilogy(range(1, 31), out, color=c, lw=2, label=rf'weight variance ${v:g}/n_{{\mathrm{{in}}}}$')
            print(name, v, 'rms layer 1, 10, 30', ['%.2g' % out[i] for i in (0, 9, 29)])
        ax.set(title=name, xlabel='layer'); ax.legend(frameon=False, fontsize=9.5)
    axs[0].set_ylabel('typical size of a hidden value')
    save(fig, '20d-signal-size-by-layer', 'Signal size in untrained 30-layer networks')


class Block(nn.Module):
    def __init__(self, w, residual, norm):
        super().__init__()
        self.norm = nn.LayerNorm(w) if norm else nn.Identity()
        self.a, self.b, self.residual = nn.Linear(w, w), nn.Linear(w, w), residual
        for l in (self.a, self.b):
            nn.init.kaiming_normal_(l.weight, nonlinearity='relu'); nn.init.zeros_(l.bias)
        if residual:
            self.b.weight.data *= .1

    def forward(self, x):
        h = self.b(torch.relu(self.a(self.norm(x))))
        return x + h if self.residual else torch.relu(h)


def train(depth, residual, norm, lr, seed, steps=600):
    X, y = digits(); X = X.flatten(1)
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(64, 64), *[Block(64, residual, norm) for _ in range(depth)], nn.Linear(64, 10))
    opt = torch.optim.SGD(m.parameters(), lr, momentum=.9); out = []
    for t in range(steps):
        i = torch.randint(1200, (64,))
        loss = CE(m(X[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
        out.append(loss.item())
    with torch.no_grad():
        final = CE(m(X[:1200]), y[:1200]).item(), accuracy(m(X[1200:]), y[1200:])
    return out, final


def depth():
    lrs = (.1, .03, .01, .003, .001)
    conf = [(d, r, n) for d in (2, 25) for r, n in ((False, False), (False, True), (True, False), (True, True))]
    res = run_jobs([(train, (*c, lr, s)) for c in conf for lr in lrs for s in range(4)], 8)
    res = iter(res); best = {}
    for c in conf:
        for lr in lrs:
            rs = [next(res) for _ in range(4)]
            tr = np.mean([np.nan_to_num(r[1][0], nan=99) for r in rs]); te = np.mean([r[1][1] for r in rs])
            if c not in best or tr < best[c][0]:
                best[c] = (tr, te, lr, np.mean([r[0] for r in rs], 0))
        print('blocks %d residual %s norm %s: train loss %.3f test acc %.3f lr %g' % (*c, *best[c][:3]))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    sm = lambda v: np.convolve(v, np.ones(15) / 15, 'valid')
    for ax, r, n, t in ((axs[0], False, False, 'Plain layers'), (axs[1], True, True, 'Residual blocks with layer norm')):
        for d, c in ((2, SAGE), (25, PLUM)):
            ax.plot(sm(best[d, r, n][3]), color=c, lw=2, label=f'{2 * d} weight layers')
        ax.set(title=t, xlabel='step', ylim=(-.05, 2.6)); ax.legend(frameon=False)
    axs[0].set_ylabel('training loss')
    save(fig, '20d-depth-with-and-without-shortcuts', 'Training shallow and deep networks on digits')


def axes():
    from matplotlib.patches import Rectangle
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, t, sel in zip(axs, ('Batch norm', 'Layer norm', 'Group norm, 2 groups'),
                          (lambda e, c: c == 1, lambda e, c: e == 1, lambda e, c: e == 1 and c < 3)):
        for e in range(5):
            for c in range(6):
                ax.add_patch(Rectangle((c, 4 - e), .92, .92, fc=PLUM if sel(e, c) else TINT['grey'], ec='white'))
        ax.set(xlim=(-.1, 6), ylim=(-.1, 5), xticks=[], yticks=[], xlabel='channels', title=t); ax.set_aspect('equal')
        ax.spines[:].set_visible(False)
    axs[0].set_ylabel('examples in the batch')
    save(fig, '20d-normalization-groups', 'Values that share one mean and one variance')


if __name__ == '__main__':
    signal(); axes(); depth()
