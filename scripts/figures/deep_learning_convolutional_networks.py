"""Figures for Deep Learning Fundamentals, chapter 7 (Convolutional Networks)."""
from matplotlib.patches import Rectangle

from deep_learning_style import *


def geometry():
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5))
    for ax, (pad, stride, t) in zip(axs, ((0, 1, 'No padding, stride 1'), (1, 1, 'Padding 1, stride 1'), (1, 2, 'Padding 1, stride 2'))):
        n = 5 + 2 * pad; out = (5 + 2 * pad - 3) // stride + 1
        print(t, 'output', out)
        off = (7 - n) / 2
        for r in range(n):
            for c in range(n):
                inside = pad <= r < n - pad and pad <= c < n - pad
                ax.add_patch(Rectangle((c + off, 6 - r - off), .94, .94, fc=TINT['plum'] if inside else 'white', ec=GREY if inside else '#c9cdd2', ls='-' if inside else ':', lw=1))
        for r in range(out):
            for c in range(out):
                ax.plot(c * stride + 1.47 + off, 6 - r * stride - 1 - off + .47, 'o', color=PLUM, ms=8)
        ax.add_patch(Rectangle((off, 6 - 2 - off), 2.94, 2.94, fill=False, ec=ROSE_T, lw=2.4))
        ax.set(xlim=(-.1, 7.1), ylim=(-.1, 7.1), xticks=[], yticks=[]); ax.set_title(t, fontsize=11); ax.set_aspect('equal'); ax.spines[:].set_visible(False)
        ax.set_xlabel(f'5 × 5 in, {out} × {out} out', color=INK)
    save(fig, '20g-padding-and-stride', 'Positions of a 3 × 3 filter on a 5 × 5 input', rect=(0, .03, 1, .97))


def receptive():
    def field(layers):
        r, j = 1, 1
        for k, s, d in layers:
            r += (k - 1) * d * j; j *= s
        return r
    print('three 3x3:', field([(3, 1, 1)] * 3), ' weights 3x(3x3)=27 vs 7x7=49', ' ten 3x3:', field([(3, 1, 1)] * 10),
          ' conv,conv,pool x3:', field([(3, 1, 1), (3, 1, 1), (2, 2, 1)] * 3), ' dilations 1 2 4 8:', field([(3, 1, d) for d in (1, 2, 4, 8)]))
    G = 0
    for s in range(200):
        torch.manual_seed(s); m = nn.Sequential(*[l for i in range(10) for l in (nn.Conv2d(1 if i == 0 else 16, 16, 3, padding=1), nn.ReLU())])
        x = torch.randn(1, 1, 31, 31, requires_grad=True); (m(x)[0, :, 15, 15] * torch.randn(16)).sum().backward(); G = G + x.grad[0, 0] ** 2
    G = G.sqrt().numpy(); G /= G.max(); E2 = G ** 2 / (G ** 2).sum()
    c = E2[15 - 4:15 + 5, 15 - 4:15 + 5].sum(); print('share of squared influence in the middle 9x9: %.3f' % c, 'area share', 81 / 441)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    for l, (w, y) in enumerate(((7, 0), (5, 1.3), (3, 2.6), (1, 3.9))):
        for i in range(9):
            on = abs(i - 4) <= w // 2
            ax.add_patch(Rectangle((i, y), .9, .7, fc=PLUM if on else TINT['grey'], ec='white'))
        ax.text(-.25, y + .35, 'input' if l == 0 else f'layer {l}', ha='right', va='center'); ax.text(9.15, y + .35, str(w) if l < 3 else '1', color=PLUM, va='center')
        if l:
            pw = w + 2
            for sgn in (-1, 1):
                ax.plot([4.45 + sgn * w / 2, 4.45 + sgn * pw / 2], [y, y - .6], color=GREY, lw=1)
    ax.set(xlim=(-1.6, 9.8), ylim=(-.2, 4.8)); ax.axis('off'); ax.set_title('Cells behind one output, along one row', fontsize=11)
    from matplotlib.colors import LinearSegmentedColormap
    im = axs[1].imshow(G, cmap=LinearSegmentedColormap.from_list('v', ['#ffffff', *VIOLET[1:]]), extent=(-15.5, 15.5, -15.5, 15.5)); axs[1].add_patch(Rectangle((-10.5, -10.5), 21, 21, fill=False, ec=ROSE_T, lw=1.6, ls='--'))
    axs[1].set_title('Influence on one output after 10 layers', fontsize=11); axs[1].set(xlabel='pixels from the center'); fig.colorbar(im, ax=axs[1], fraction=.045, label='relative influence')
    save(fig, '20g-receptive-fields', 'Receptive fields of stacked 3 × 3 convolutions', rect=(0, .03, 1, .97))


def equivariance():
    X, _ = digits(); x = nn.functional.pad(X[:200, None], (6, 6, 6, 6)); torch.manual_seed(0)
    c = nn.Conv2d(1, 8, 3, padding=1); s = nn.Sequential(c, nn.ReLU(), nn.MaxPool2d(2))
    with torch.no_grad():
        for name, f, k in (('conv, shift 1', c, 1), ('conv+pool, shift 2', s, 2)):
            a = f(shift(x, k, 0)); b = shift(f(x), 1, 0)
            b2 = b - 0
            bias = (a - b2)[..., 2:-2, 2:-2].abs().max().item(); print(name, 'largest difference %.1e' % bias)
        a = s(shift(x, 1, 0)); b = s(x); print('conv+pool, shift 1: relative change vs unshifted %.2f' % ((a - b).norm() / (b - b.mean()).norm()))


if __name__ == '__main__':
    geometry(); receptive(); equivariance()
