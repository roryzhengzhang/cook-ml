"""Figures for Deep Learning Fundamentals, chapter 5 (Regularization)."""
from scipy.ndimage import rotate

from deep_learning_style import *

N = 200


def cnn(drop=0.):
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                         nn.Flatten(), nn.Dropout(drop), nn.Linear(1024, 64), nn.ReLU(), nn.Dropout(drop), nn.Linear(64, 10))


def jitter(x):
    """Random one-pixel shifts and small rotations."""
    th = (torch.rand(len(x)) - .5) * .5
    t = (torch.randint(-1, 2, (len(x), 2)) * 2 / 8).float()
    A = torch.stack([torch.stack([th.cos(), -th.sin(), t[:, 0]], 1), torch.stack([th.sin(), th.cos(), t[:, 1]], 1)], 1)
    return nn.functional.grid_sample(x, nn.functional.affine_grid(A, x.shape, align_corners=False), align_corners=False)


def train(kind, seed):
    X, y = digits(); X = X[:, None]
    torch.manual_seed(seed)
    tr = torch.randperm(1000)[:N]                     # a different small training set for every seed
    Xt, yt, Xe, ye = X[tr], y[tr], X[1000:], y[1000:]
    m = cnn(.5 if kind == 'dropout' else 0.)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1. if kind == 'weight decay' else 0.)
    lossf = nn.CrossEntropyLoss(label_smoothing=.1 if kind == 'label smoothing' else 0.)
    for _ in range(1500):
        i = torch.randint(N, (50,)); xb, yb = Xt[i], yt[i]
        if kind == 'augmentation':
            xb = jitter(xb)
        if kind == 'mixup':
            lam = float(np.random.default_rng(int(torch.randint(1 << 30, (1,)))).beta(.4, .4)); j = torch.randperm(50)
            out = m(lam * xb + (1 - lam) * xb[j]); loss = lam * CE(out, yb) + (1 - lam) * CE(out, yb[j])
        else:
            loss = lossf(m(xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return accuracy(m(Xt), yt), accuracy(m(Xe), ye), torch.softmax(m(Xe), 1).numpy()


def ensemble(seed):
    """Five networks that share one training set and differ in their random start."""
    X, y = digits(); X = X[:, None]
    torch.manual_seed(seed); tr = torch.randperm(1000)[:N]
    P = []
    for k in range(5):
        torch.manual_seed(1000 * k + seed + 77); m = cnn(); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for _ in range(1500):
            i = tr[torch.randint(N, (50,))]
            opt.zero_grad(); CE(m(X[i]), y[i]).backward(); opt.step()
        with torch.no_grad():
            P.append(torch.softmax(m(X[1000:]), 1))
    return 1., accuracy(torch.stack(P).mean(0), y[1000:]), None


def comparison():
    kinds = ['none', 'dropout', 'weight decay', 'label smoothing', 'mixup', 'augmentation']
    S = 12
    res = run_jobs([(train, (k, s)) for k in kinds for s in range(S)] + [(ensemble, (s,)) for s in range(S)], 8)
    acc = {k: np.array([r[1] for r in res[i * S:(i + 1) * S]]) for i, k in enumerate(kinds + ['ensemble of 5'])}
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, (k, v) in enumerate(sorted(acc.items(), key=lambda kv: kv[1].mean())):
        d = v - acc['none']
        print(f'{k:16s} test {v.mean():.3f} (min {v.min():.3f} max {v.max():.3f}), paired gain {d.mean():+.3f} se {d.std(ddof=1) / S ** .5:.3f}, train {np.mean([r[0] for r in res[(kinds + ["ensemble of 5"]).index(k) * S:][:S]]):.3f}')
        ax.scatter(100 * v, np.full(S, i), color=PLUM, alpha=.3, s=22); ax.scatter([100 * v.mean()], [i], color=PLUM, s=90, marker='D', zorder=3)
        ax.text(100 * v.mean(), i + .27, f'{100 * v.mean():.1f}%', ha='center', fontsize=9.5)
    ax.set_yticks(range(len(acc)), [k for k, _ in sorted(acc.items(), key=lambda kv: kv[1].mean())], color=INK); ax.set(xlabel='test accuracy (%)', ylim=(-.5, len(acc) - .3))
    save(fig, '20e-regularizers-compared', 'Regularizers on a small training set of 200 digits')


def augmentations():
    X, y = digits(); i = int((y == 4).nonzero()[2]); j = int((y == 9).nonzero()[1])
    a, b = X[i], X[j]; rng = np.random.default_rng(1)
    cut = a.clone(); cut[2:5, 3:6] = 0
    ims = [('Original 4', a), ('Shift', shift(a, 1, 0)), ('Rotation', rotate(a.numpy(), 15, reshape=False, order=1)), ('Noise', np.clip(a + rng.normal(0, .15, (8, 8)), 0, 1)), ('Cutout', cut), ('Mixup, 70% 4, 30% 9', .7 * a + .3 * b)]
    fig, axs = plt.subplots(1, 6, figsize=(12, 2.7))
    for ax, (t, im) in zip(axs, ims):
        ax.imshow(im, cmap='Purples', vmin=0, vmax=1); ax.set_title(t, fontsize=10.5); ax.set(xticks=[], yticks=[]); ax.spines[:].set_visible(False)
    save(fig, '20e-augmented-digits', 'One training image and five changed copies')


def memorize(random, seed):
    X, y = digits(); X = X.flatten(1); torch.manual_seed(seed)
    yt = torch.randint(10, (1000,)) if random else y[:1000]
    m = nn.Sequential(nn.Linear(64, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)); opt = torch.optim.Adam(m.parameters(), 1e-3); out = []
    for e in range(60):
        for i in torch.randperm(1000).split(50):
            opt.zero_grad(); CE(m(X[i]), yt[i]).backward(); opt.step()
        with torch.no_grad():
            out.append(accuracy(m(X[:1000]), yt))
    with torch.no_grad():
        return out, accuracy(m(X[1000:]), y[1000:]), count(m)


if __name__ == '__main__':
    augmentations()
    for r in (False, True):
        R = run_jobs([(memorize, (r, s)) for s in range(4)])
        c = np.mean([v[0] for v in R], 0); print('random labels' if r else 'true labels', 'train acc epoch 1 5 20 60', c[[0, 4, 19, 59]].round(3), 'first epoch >=.995', int((c >= .995).argmax()) + 1, 'test', np.mean([v[1] for v in R]).round(3), R[0][2])
    comparison()
