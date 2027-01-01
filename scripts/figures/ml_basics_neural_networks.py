"""Figures for Machine Learning Fundamentals, chapter 11 (Neural Networks).

Run from the repo root:  python3 scripts/figures/ml_basics_neural_networks.py
Writes PNGs to public/images/machine-learning-basics/ and prints every number the chapter quotes.
"""
import numpy as np
import torch
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_digits, make_moons
from torch import nn

from ml_basics_style import CYAN_T, GREY, INK, MUTED, PLUM, ROSE, ROSE_T, SAGE, SAGE_T, plt, save

torch.set_num_threads(1)
CE = nn.CrossEntropyLoss()
SWITCHES = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])


def accuracy(scores, y):
    return (scores.argmax(1) == y).float().mean().item()


def perceptron():
    for name, labels in (('either switch (OR)', [0, 1, 1, 1]), ('exactly one (XOR)', [0, 1, 1, 0])):
        w, b = np.zeros(2), 0.0
        for sweep in range(1, 9):
            misses = 0
            for x, y in zip(SWITCHES, labels):
                guess = int(w @ x + b > 0)
                w, b, misses = w + (y - guess) * x, b + (y - guess), misses + (guess != y)
            print(name, 'sweep', sweep, 'misses', misses, 'w', w, 'b', b)
            if misses == 0:
                break


def hidden_layer():
    on = np.array([False, True, True, False])
    H = np.stack([SWITCHES.sum(1) > .5, SWITCHES.sum(1) > 1.5], 1).astype(float)
    print('hidden', H.tolist(), 'output', (H[:, 0] - H[:, 1] - .5 > 0).astype(int))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
    t = np.array([-1, 2.5])
    axs[0].fill_between(t, .5 - t, 1.5 - t, color=PLUM, alpha=.10, lw=0)
    for c in (.5, 1.5):
        axs[0].plot(t, c - t, color=INK, lw=1.3)
    axs[1].fill_between(t, -9, t - .5, color=PLUM, alpha=.10, lw=0)
    axs[1].plot(t, t - .5, color=INK, lw=1.3)
    for ax, P in ((axs[0], SWITCHES), (axs[1], H)):
        ax.scatter(*P[on].T, color=PLUM, s=110, zorder=3)
        ax.scatter(*P[~on].T, color=GREY, s=110, marker='s', zorder=3)
        ax.set(xlim=(-.45, 1.7), ylim=(-.45, 1.5), xticks=[0, 1], yticks=[0, 1])
        ax.set_aspect('equal')
    for (x, y), s in zip(SWITCHES, ('off', 'on', 'on', 'off')):
        axs[0].annotate(s, (x, y), xytext=(10, 7), textcoords='offset points', color=PLUM if s == 'on' else MUTED)
    axs[1].annotate('off', (0, 0), xytext=(-8, 11), textcoords='offset points', color=MUTED, ha='center')
    axs[1].annotate('off', (1, 1), xytext=(-8, 11), textcoords='offset points', color=MUTED, ha='center')
    axs[1].annotate('on (both cases)', (1, 0), xytext=(0, -20), textcoords='offset points', color=PLUM, ha='center')
    axs[0].set(title='The two switches', xlabel='switch $x_1$', ylabel='switch $x_2$')
    axs[1].set(title='The two hidden units', xlabel='$h_1$, at least one switch up', ylabel='$h_2$, both switches up')
    save(fig, '18k-two-switches-and-a-hidden-layer', 'The switch problem before and after a hidden layer')


def activations():
    z = np.linspace(-5, 5, 601)
    s = 1 / (1 + np.exp(-z))
    print('sigmoid slope at 0, 2, 5:', [(round(float(np.interp(v, z, s * (1 - s))), 4)) for v in (0, 2, 5)],
          '0.25**10 =', .25 ** 10)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    relu_slope = np.where(z > 0, 1.0, np.nan), np.where(z < 0, 0.0, np.nan)
    for v, dv, c, name in ((s, s * (1 - s), PLUM, 'sigmoid'), (np.tanh(z), 1 - np.tanh(z) ** 2, CYAN_T, 'tanh')):
        axs[0].plot(z, v, color=c, lw=2.2, label=name)
        axs[1].plot(z, dv, color=c, lw=2.2)
    axs[0].plot(z, np.maximum(0, z), color=SAGE, lw=2.2, label='ReLU')
    for part in relu_slope:
        axs[1].plot(z, part, color=SAGE, lw=2.2)
    axs[0].set(title='Output', xlabel='linear score z', ylim=(-1.3, 3))
    axs[1].set(title='Slope', xlabel='linear score z', ylim=(-.07, 1.15))
    axs[0].legend(frameon=False, loc='upper left')
    save(fig, '18k-activation-functions', 'Three activation functions and their slopes')


def backprop():
    def passes(w1, b1, w2, b2, x=3., y=4.):
        z = w1 * x + b1
        h = max(z, 0)
        out = w2 * h + b2
        d = 2 * (out - y)
        dz = d * w2 * (z > 0)
        return z, h, out, (out - y) ** 2, dict(dyhat=d, dw2=d * h, db2=d, dh=d * w2, dz=dz, dw1=dz * x, db1=dz)
    z, h, out, loss, g = passes(1, -1, .5, 0)
    print('forward', z, h, out, loss, g)
    print('nudge w1 by .01:', passes(1.01, -1, .5, 0)[:4], 'change', passes(1.01, -1, .5, 0)[3] - loss)
    step = .02
    new = (1 - step * g['dw1'], -1 - step * g['db1'], .5 - step * g['dw2'], -step * g['db2'])
    print('after one step', new, passes(*new)[:4])

    fig, ax = plt.subplots(figsize=(10, 3.7))
    ax.set(xlim=(0, 10), ylim=(.35, 3.2))
    ax.axis('off')
    nodes = [(.7, 'x = 3', None), (2.9, 'z = 2', '−3'), (5.0, 'h = 2', '−3'), (7.1, 'ŷ = 1', '−6'), (9.2, 'L = 9', None)]
    for x, text, grad in nodes:
        ax.add_patch(FancyBboxPatch((x - .55, 1.75), 1.1, .6, boxstyle='round,pad=0.03,rounding_size=.1',
                                    fc='#f6f1f7', ec=PLUM, lw=1.4))
        ax.text(x, 2.05, text, ha='center', va='center', fontsize=12.5)
        if grad:
            ax.text(x, 1.42, f'slope {grad}', ha='center', va='center', color=ROSE_T, fontsize=11)
    for (a, *_), (b, *_), op in zip(nodes, nodes[1:], ('$w_1$ = 1\n$b_1$ = −1', 'ReLU', '$w_2$ = 0.5\n$b_2$ = 0', 'compare with\ny = 4')):
        ax.annotate('', (b - .62, 2.05), (a + .62, 2.05), arrowprops=dict(arrowstyle='->', color=INK, lw=1.5))
        ax.text((a + b) / 2, 2.55, op, ha='center', va='bottom', fontsize=11)
    for a, b, factor in ((9.2, 7.1, None), (7.1, 5.0, '× 0.5'), (5.0, 2.9, '× 1')):
        ax.annotate('', (b + .6, 1.35), (a - .6, 1.35), arrowprops=dict(arrowstyle='->', color=ROSE, lw=1.8))
        if factor:
            ax.text((a + b) / 2, 1.12, factor, ha='center', va='center', color=ROSE_T, fontsize=10.5)
    ax.text(1.8, .62, 'slope for $w_1$: −3 × 3 = −9\nslope for $b_1$: −3', ha='center', va='center', color=ROSE_T, fontsize=11)
    ax.text(6.05, .62, 'slope for $w_2$: −6 × 2 = −12\nslope for $b_2$: −6', ha='center', va='center', color=ROSE_T, fontsize=11)
    save(fig, '18k-forward-and-backward-pass', 'A forward pass and the slopes sent back')


def digit_data():
    data = load_digits()
    order = torch.tensor(np.random.default_rng(0).permutation(len(data.target)))
    return torch.tensor(data.images / 16, dtype=torch.float32), torch.tensor(data.target), order


def optimizers():
    images, y, order = digit_data()
    X, tr, va = images.flatten(1), order[:1000], order[1000:1400]
    print('one-hidden-layer parameters', 64 * 32 + 32, 32 * 10 + 10, 64 * 32 + 32 + 330)
    for name, make in (('plain .1', lambda p: torch.optim.SGD(p, .1)), ('plain 1', lambda p: torch.optim.SGD(p, 1.)),
                       ('momentum .1', lambda p: torch.optim.SGD(p, .1, momentum=.9)),
                       ('Adam .01', lambda p: torch.optim.Adam(p, .01))):
        runs = []
        for seed in range(5):
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
            opt, hist = make(model.parameters()), []
            for _ in range(20):
                for i in torch.randperm(1000).split(50):
                    opt.zero_grad()
                    CE(model(X[tr[i]]), y[tr[i]]).backward()
                    opt.step()
                with torch.no_grad():
                    out = model(X[va])
                    hist.append((CE(out, y[va]).item(), accuracy(out, y[va])))
            runs.append(hist)
        m = np.mean(runs, 0)
        print(name, {e: m[e - 1].round(3).tolist() for e in (1, 5, 20)})


def deep_gradients():
    data = load_digits()
    X = torch.tensor(data.data / 16, dtype=torch.float32)[:200]
    X, y = (X - X.mean(0)) / (X.std(0) + 1e-6), torch.tensor(data.target)[:200]

    def sizes(act, variance, norm=False, depth=20, width=100):
        logs = []
        for seed in range(5):
            torch.manual_seed(seed)
            h, weights = X, []
            for layer in range(depth + 1):
                W = torch.randn(h.shape[1], width if layer < depth else 10) * (variance / h.shape[1]) ** .5
                weights.append(W.requires_grad_())
                h = h @ W
                if layer < depth:
                    if norm:
                        h = (h - h.mean(1, keepdim=True)) / h.std(1, keepdim=True)
                    h = act(h)
            CE(h, y).backward()
            logs.append([np.log10(W.grad.norm().item()) for W in weights])
        g = 10 ** np.mean(logs, 0)
        return g[0], g[-2], g[-1]
    print('weight std for 100 inputs: 2/n', (2 / 100) ** .5, '4/n', (4 / 100) ** .5, ' 2**10 =', 2 ** 10)
    for name, args in (('sigmoid 1/n', (torch.sigmoid, 1)), ('relu 2/n', (torch.relu, 2)), ('relu 4/n', (torch.relu, 4)),
                       ('relu 4/n + layer norm', (torch.relu, 4, True))):
        print(name, 'gradient size: first hidden, last hidden, output', ['%.2g' % v for v in sizes(*args)])


def regularization():
    def moons(n, seed):
        X, y = make_moons(n, noise=.35, random_state=seed)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    (Xt, yt), (Xv, yv), (Xe, ye) = moons(80, 1), moons(400, 2), moons(4000, 3)
    kept, curves = {}, {}
    print('parameters', 2 * 128 + 128 + 128 * 128 + 128 + 128 * 2 + 2)
    for name, drop, lam in (('none', 0, 0), ('decay .003', 0, .003), ('decay .01', 0, .01), ('decay .03', 0, .03), ('dropout .5', .5, 0)):
        runs = []
        for seed in range(6):
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 128), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(128, 2))
            opt, hist = torch.optim.Adam(model.parameters(), .003), []
            weights = [p for n, p in model.named_parameters() if 'weight' in n]
            for step in range(1, 1501):
                model.train()
                opt.zero_grad()
                (CE(model(Xt), yt) + lam / 2 * sum((w ** 2).sum() for w in weights)).backward()
                opt.step()
                if step % 10 == 0:
                    model.eval()
                    with torch.no_grad():
                        hist.append([v for X, y in ((Xt, yt), (Xv, yv), (Xe, ye)) for v in (CE(model(X), y).item(), accuracy(model(X), y))])
            runs.append(hist)
            kept.setdefault(name, model.eval())
        R = np.array(runs)
        curves[name] = R[0]
        best = R[:, :, 2].argmin(1)
        print(name, 'train loss/acc, val, test at the end', R[:, -1].mean(0).round(3), '| stopped at', (10 * best + 10).tolist(),
              np.mean([R[i, b] for i, b in enumerate(best)], 0).round(3))

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.1))
    a, b = np.meshgrid(np.linspace(-2, 3.1, 300), np.linspace(-1.7, 2.3, 300))
    grid = torch.tensor(np.c_[a.ravel(), b.ravel()], dtype=torch.float32)
    for ax, name, title in ((axs[0], 'none', 'No regularization'), (axs[1], 'decay .01', 'Weight decay')):
        with torch.no_grad():
            side = kept[name](grid).argmax(1).reshape(a.shape).numpy()
        ax.contourf(a, b, side, levels=[-.5, .5, 1.5], colors=['#e3efe6', '#fdeef0'])
        ax.contour(a, b, side, levels=[.5], colors=INK, linewidths=1.3)
        t = yt.numpy()
        ax.scatter(*Xt.numpy()[t == 0].T, color=SAGE, s=22)
        ax.scatter(*Xt.numpy()[t == 1].T, color=ROSE_T, s=26, marker='^')
        ax.set(title=title, xlabel='feature 1', ylabel='feature 2')
    steps = np.arange(10, 1501, 10)
    c = curves['none']
    axs[2].plot(steps, c[:, 0], color=SAGE, lw=2)
    axs[2].plot(steps, c[:, 2], color=PLUM, lw=2)
    stop = c[:, 2].argmin()
    axs[2].scatter([steps[stop]], [c[stop, 2]], color=PLUM, zorder=3, s=35)
    axs[2].annotate(f'lowest, step {steps[stop]}', (steps[stop], c[stop, 2]), xytext=(330, .62), fontsize=9.5,
                    arrowprops=dict(arrowstyle='-', color=GREY), va='center')
    axs[2].text(600, 1.95, 'validation loss', color=PLUM, ha='right')
    axs[2].text(1000, .1, 'training loss', color=SAGE_T)
    axs[2].set(title='Loss without regularization', xlabel='training step', ylabel='cross entropy', ylim=(-.05, None))
    save(fig, '18k-overfitting-and-weight-decay', 'Overfitting in a network with 17,154 parameters')


def convolution():
    images, y, order = digit_data()
    V = np.array([[-1, 0, 1]] * 3)
    print('patches', (V * np.array([[0, 0, 9]] * 3)).sum(), (V * np.full((3, 3), 9)).sum())
    print('dense layer to 36 outputs', 64 * 36 + 36, 'one filter', 10)
    img = load_digits().images[7]
    slide = lambda F: np.array([[(img[r:r + 3, c:c + 3] * F).sum() for c in range(6)] for r in range(6)])
    fig, axs = plt.subplots(1, 3, figsize=(10, 4.1))
    for ax, M, title, top in ((axs[0], img, 'Input, 8 by 8', 16), (axs[1], slide(V), 'Left-to-right filter, 6 by 6', None),
                              (axs[2], slide(V.T), 'Top-to-bottom filter, 6 by 6', None)):
        lim = top or 48
        ax.imshow(M, cmap='Greys' if top else 'PRGn_r', vmin=0 if top else -lim, vmax=lim)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                v = M[r, c]
                ax.text(c, r, f'{v:.0f}'.replace('-', '−'), ha='center', va='center', fontsize=9.5,
                        color='white' if (v > 9 if top else abs(v) > 28) else INK)
        ax.set_title(title, fontsize=11)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
    save(fig, '18k-filters-on-a-digit', 'Two hand-written filters on a handwritten 7')
    print('digit label', load_digits().target[7], 'vertical map row 0', slide(V)[0])

    X, tr, te = images[:, None], order[:1000], order[1400:]

    def shifted(x, by):
        out = torch.zeros_like(x)
        if by > 0:
            out[..., by:] = x[..., :-by]
        elif by < 0:
            out[..., :by] = x[..., -by:]
        else:
            out = x
        return out
    nets = {'dense': lambda: nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)),
            'conv, pool, dense': lambda: nn.Sequential(nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(144, 10)),
            'two conv, whole-map max': lambda: nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                                 nn.Conv2d(12, 20, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(20, 10))}
    for name, make in nets.items():
        runs = []
        for seed in range(6):
            torch.manual_seed(seed)
            model = make()
            opt = torch.optim.Adam(model.parameters(), .003)
            for _ in range(60):
                for i in torch.randperm(1000).split(50):
                    opt.zero_grad()
                    CE(model(X[tr[i]]), y[tr[i]]).backward()
                    opt.step()
            with torch.no_grad():
                runs.append([accuracy(model(shifted(X[te], by)), y[te]) for by in (-1, 0, 1)])
        m = np.mean(runs, 0)
        print(name, 'parameters', sum(p.numel() for p in model.parameters()), 'left, none, right', m.round(3), 'mean shifted', round((m[0] + m[2]) / 2, 3))


if __name__ == '__main__':
    perceptron()
    hidden_layer()
    activations()
    backprop()
    optimizers()
    deep_gradients()
    regularization()
    convolution()
