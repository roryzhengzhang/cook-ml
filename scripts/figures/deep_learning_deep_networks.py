"""Figures for Deep Learning Fundamentals, chapter 1 (Deep Networks)."""
from deep_learning_style import *


def folding():
    x = np.linspace(0, 1, 4001)
    tent = lambda v: 2 * np.maximum(0, v) - 4 * np.maximum(0, v - .5)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, k in zip(axs, (1, 2, 4)):
        y = x
        for _ in range(k):
            y = tent(y)
        pieces = 1 + (np.abs(np.diff(y, 2)) > 1e-6).sum()
        slopes = np.sign(np.diff(y))
        print('depth', k, 'pieces', 1 + (np.diff(slopes) != 0).sum(), pieces, 'hidden units', 2 * k)
        ax.plot(x, y, color=PLUM, lw=2)
        ax.set(title=f'{k} hidden layer' + 's' * (k > 1), xlabel='input $x$')
    axs[0].set_ylabel('output')
    save(fig, '20a-folding-with-depth', 'The same two-unit layer applied 1, 2 and 4 times')


def representations():
    X, y = digits()
    X = X.flatten(1)
    tr, te = slice(0, 1200), slice(1200, None)
    torch.manual_seed(0)
    blocks = nn.ModuleList([nn.Sequential(nn.Linear(a, 64), nn.ReLU()) for a in (64, 64, 64)])
    head = nn.Linear(64, 10)
    opt = torch.optim.Adam([*blocks.parameters(), *head.parameters()], 1e-3)
    for _ in range(40):
        for i in torch.randperm(1200).split(50):
            h = X[i]
            for b in blocks:
                h = b(h)
            opt.zero_grad(); CE(head(h), y[i]).backward(); opt.step()
    with torch.no_grad():
        hs = [X]
        for b in blocks:
            hs.append(b(hs[-1]))
        print('test accuracy', accuracy(head(hs[-1][te]), y[te]))
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 4))
    cols = TEN
    for ax, k, t in zip(axs, (0, 1, 3), ('Raw pixels', 'After hidden layer 1', 'After hidden layer 3')):
        h = hs[k][te].numpy()
        H = hs[k].numpy()
        # nearest class mean, a simple measure of how grouped the classes are
        means = np.stack([H[tr][y[tr] == c].mean(0) for c in range(10)])
        d = ((h[:, None] - means) ** 2).sum(-1)
        # Ratio of within-class to total variance
        mu = h.mean(0); yy = y[te].numpy()
        within = sum(((h[yy == c] - h[yy == c].mean(0)) ** 2).sum() for c in range(10)) / ((h - mu) ** 2).sum()
        print(t, 'nearest-mean accuracy %.3f' % (d.argmin(1) == yy).mean(), 'within-class share %.3f' % within)
        u, s, v = np.linalg.svd(h - mu, full_matrices=False)
        p = u[:, :2] * s[:2]
        for c in range(10):
            ax.scatter(*p[yy == c].T, s=9, color=cols[c], alpha=.35)
        for c in range(10):
            m = np.median(p[yy == c], 0)
            ax.text(*m, str(c), fontsize=13, weight='bold', ha='center', va='center', color=INK,
                    bbox=dict(fc='white', ec=cols[c], boxstyle='circle,pad=.18', lw=1.4))
        ax.set(title=t, xticks=[], yticks=[])
    save(fig, '20a-representations-by-layer', 'Test digits seen through a trained network (first two principal components)')


def width_and_depth():
    """Same parameter budget, one hidden layer or several, fitting a function built by nesting."""
    print('params 1x96', 96 * 2 + 97, ' 3x11:', 22 + 11 * 12 * 2 + 12)
    res = run_jobs([(fit, (w, d, s)) for w, d in ((96, 1), (11, 3)) for s in range(10)])
    print('shallow mse', np.sort(np.round(res[:10], 4)), 'deep mse', np.sort(np.round(res[10:], 4)))


def fit(w, d, seed):
    torch.manual_seed(seed)
    x = torch.linspace(0, 1, 513)[:, None]
    y = x
    for _ in range(3):
        y = 1 - (2 * y - 1).abs()
    layers, a = [], 1
    for _ in range(d):
        layers += [nn.Linear(a, w), nn.ReLU()]; a = w
    net = nn.Sequential(*layers, nn.Linear(a, 1))
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6000)
    for _ in range(6000):
        opt.zero_grad(); loss = ((net(x) - y) ** 2).mean(); loss.backward(); opt.step(); sch.step()
    return loss.item()


if __name__ == '__main__':
    folding(); representations(); width_and_depth()
