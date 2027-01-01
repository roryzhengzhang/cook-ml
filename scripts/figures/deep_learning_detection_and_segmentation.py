"""Figures for Deep Learning Fundamentals, chapter 9 (Detection and Segmentation)."""
from matplotlib.patches import Rectangle

from deep_learning_style import *


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def boxes():
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9)); A = (0, 0, 10, 10)
    for ax, B in zip(axs, ((1, 1, 11, 11), (3, 3, 13, 13), (6, 6, 16, 16))):
        v = iou(A, B); print('offset', B[0], 'IoU %.3f' % v)
        ax.add_patch(Rectangle((B[0], B[1]), 10 - B[0], 10 - B[1], fc=TINT['plum'])); ax.add_patch(Rectangle((0, 0), 10, 10, fill=False, ec=SAGE, lw=2.4)); ax.add_patch(Rectangle(B[:2], 10, 10, fill=False, ec=PLUM, lw=2.4))
        ax.set(xlim=(-1, 17), ylim=(-1, 17), xticks=[], yticks=[]); ax.set_aspect('equal'); ax.spines[:].set_visible(False); ax.set_title(f'shifted by {B[0]} each way, IoU {v:.2f}', fontsize=11)
    axs[0].text(0, -.3, 'true box', color=SAGE_T, va='top', fontsize=10); axs[0].text(11, 11.4, 'predicted box', color=PLUM, ha='right', va='bottom', fontsize=10)
    save(fig, '20i-intersection-over-union', 'Overlap of two 10 × 10 boxes')
    P = [(10, 10, 50, 50, .95), (12, 12, 52, 52, .9), (8, 14, 48, 54, .75), (60, 20, 90, 60, .8), (62, 18, 92, 58, .6)]
    keep = []
    for p in sorted(P, key=lambda q: -q[4]):
        if all(iou(p, k) <= .5 for k in keep): keep.append(p)
    print('NMS IoUs', round(iou(P[0], P[1]), 3), round(iou(P[0], P[2]), 3), round(iou(P[3], P[4]), 3), 'kept scores', [k[4] for k in keep])


def focal():
    for p in (.9, .99, .1): print('p', p, 'CE %.4f' % -np.log(p), 'focal g=2 %.6f' % (-(1 - p) ** 2 * np.log(p)))
    print('100000 easy at .99 and 10 hard at .1: CE', 1e5 * -np.log(.99), 10 * -np.log(.1), 'focal', 1e5 * .01 ** 2 * -np.log(.99), 10 * .81 * -np.log(.1))


def scenes(n, seed, S=48):
    """Noisy pictures of thin rings, filled disks and squares. Labels 0 to 3, one per pixel."""
    r = np.random.default_rng(seed); X = r.normal(0, .25, (n, 1, S, S)).astype('float32'); Y = np.zeros((n, S, S), int); yy, xx = np.mgrid[:S, :S]
    for i in range(n):
        for _ in range(3):
            k = r.integers(1, 4); c = r.uniform(8, S - 8, 2); R = r.uniform(5, 9); d = np.hypot(yy - c[0], xx - c[1])
            m = (abs(d - R) < 1) if k == 1 else d < R if k == 2 else (abs(yy - c[0]) < R * .8) & (abs(xx - c[1]) < R * .8)
            Y[i][m] = k; X[i, 0][m] = X[i, 0][m] * .6 + .8
    return torch.tensor(X), torch.tensor(Y)


class UNet(nn.Module):
    def __init__(self, skip, w=16):
        super().__init__(); self.skip = skip
        C = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())
        self.d = nn.ModuleList([C(1, w), C(w, 2 * w), C(2 * w, 4 * w), C(4 * w, 4 * w)]); self.u = nn.ModuleList([C(8 * w, 2 * w), C(4 * w, w), C(2 * w, w)]); self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x):
        s = []
        for i, d in enumerate(self.d):
            x = d(x if i == 0 else nn.functional.max_pool2d(x, 2)); s.append(x)
        for u, k in zip(self.u, s[2::-1]):
            x = nn.functional.interpolate(x, scale_factor=2); x = u(torch.cat([x, k if self.skip else torch.zeros_like(k)], 1))
        return self.out(x)


def seg(skip, seed):
    X, Y = scenes(400, 1); Xe, Ye = scenes(100, 2); torch.manual_seed(seed); m = UNet(skip); opt = torch.optim.Adam(m.parameters(), 3e-3); T = 350
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    for _ in range(T):
        i = torch.randint(400, (16,)); opt.zero_grad(); CE(m(X[i]), Y[i]).backward(); opt.step(); sch.step()
    m.eval()
    with torch.no_grad(): p = m(Xe).argmax(1)
    I = [((p == c) & (Ye == c)).sum().item() / ((p == c) | (Ye == c)).sum().item() for c in range(4)]
    return I, (p == Ye).float().mean().item(), p[:8].numpy(), count(m)


def segmentation():
    Xe, Ye = scenes(100, 2); print('background share', (Ye == 0).float().mean().item())
    R = run_jobs([(seg, (k, s)) for k in (False, True) for s in range(3)], 6); A, B = R[:3], R[3:]
    for n, r in (('no skips', A), ('skips', B)): print(n, 'IoU background ring disk square', np.mean([x[0] for x in r], 0).round(3), 'mean', np.mean([x[0] for x in r]).round(3), 'pixel acc', round(np.mean([x[1] for x in r]), 3), 'params', r[0][3])
    from matplotlib.colors import ListedColormap
    j = next(i for i in range(8) if all((Ye[i] == c).sum() > 40 for c in range(4)) and (Ye[i] == 2).sum() + (Ye[i] == 3).sum() > 280); cm = ListedColormap(['white', PLUM, CYAN, SAGE])
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.7))
    for ax, t, im in zip(axs, ('Input', 'True labels', 'Without skip connections', 'With skip connections'), (Xe[j, 0], Ye[j], A[0][2][j], B[0][2][j])):
        ax.imshow(im, cmap='Greys' if t == 'Input' else cm, **({} if t == 'Input' else dict(vmin=0, vmax=3, interpolation='nearest'))); ax.set_title(t, fontsize=11); ax.set(xticks=[], yticks=[])
        for s in ax.spines.values(): s.set(visible=True, color=GREY)
    save(fig, '20i-segmentation-with-skips', 'Segmentation of a noisy synthetic image')


def unet():
    fig, ax = canvas(12, 5, (11, 4.8))
    L = [(0.4, 3.9, 1.5, '48 × 48, 16'), (1.5, 2.7, 1.5, '24 × 24, 32'), (2.6, 1.5, 1.5, '12 × 12, 64'), (5.2, .3, 1.6, '6 × 6, 64')]
    Rr = [(7.9, 1.5, 1.5, '12 × 12, 32'), (9.0, 2.7, 1.5, '24 × 24, 16'), (10.1, 3.9, 1.5, '48 × 48, 16')]
    for x, y, w, t in L: box(ax, (x, y), w, .6, t, TINT['plum'], fs=10)
    for x, y, w, t in Rr: box(ax, (x, y), w, .6, t, TINT['sage'], fs=10)
    for a, b in zip(L, L[1:]): arrow(ax, (a[0] + a[2] / 2, a[1]), (b[0] + (.4 if b is not L[3] else 0), b[1] + (.6 if b is not L[3] else .3)))
    arrow(ax, (6.8, .6), (8.6, 1.5))
    for a, b in zip(Rr, Rr[1:]): arrow(ax, (a[0] + 1.1, a[1] + .6), (b[0] + .5, b[1]))
    for a, b in zip(L[:3], Rr[::-1]): arrow(ax, (a[0] + a[2], a[1] + .3), (b[0], b[1] + .3), ROSE_T, ls='--')
    ax.text(6, 4.33, 'skip connections carry fine detail across', ha='center', color=ROSE_T); ax.text(.3, 2.0, 'shrink', color=PLUM); ax.text(10.9, 2.0, 'grow', color=SAGE_T)
    save(fig, '20i-u-net', 'U-Net with sizes written as height × width, channels')


if __name__ == '__main__':
    boxes(); focal(); unet(); segmentation()
