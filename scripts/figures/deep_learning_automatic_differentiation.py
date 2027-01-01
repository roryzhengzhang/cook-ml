"""Figures for Deep Learning Fundamentals, chapter 2 (Automatic Differentiation)."""
from deep_learning_style import *


def graph():
    a, b = (torch.tensor(v, requires_grad=True) for v in (2., 3.))
    c = a * b; d = a + 1; c.retain_grad(); d.retain_grad()
    L = c * d; L.backward()
    print('L', L.item(), 'grads a b c d', a.grad.item(), b.grad.item(), c.grad.item(), d.grad.item())
    fig, ax = canvas(10, 4.4, (10, 4.4))
    pos = {'a': (.3, 1.0), 'b': (.3, 3.1), 'c': (4.0, 2.8), 'd': (4.0, .7), 'L': (7.9, 1.75)}
    text = {'a': 'a = 2', 'b': 'b = 3', 'c': 'c = a × b = 6', 'd': 'd = a + 1 = 3', 'L': 'L = c × d = 18'}
    w = {'a': 1.2, 'b': 1.2, 'c': 1.9, 'd': 1.9, 'L': 1.9}
    for k, (x, y) in pos.items():
        box(ax, (x, y), w[k], .7, text[k], TINT['plum'] if k in 'ab' else TINT['grey'] if k != 'L' else TINT['sage'])
    for k, g in (('a', '9 + 6 = 15'), ('b', '6'), ('c', '3'), ('d', '6'), ('L', '1')):
        x, y = pos[k]
        ax.text(x + w[k] / 2, y - .24, f'slope {g}', ha='center', va='center', color=ROSE_T, fontsize=11)
    for s, t, lab, off in (('b', 'c', '× 2', .22), ('a', 'c', '× 3', .28), ('a', 'd', '× 1', -.25), ('c', 'L', '× 3', .25), ('d', 'L', '× 6', -.28)):
        p = (pos[s][0] + w[s] + .05, pos[s][1] + .35); q = (pos[t][0] - .06, pos[t][1] + .35 + (.12 if s in 'bc' else -.12))
        arrow(ax, p, q)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + off, lab, color=ROSE_T, ha='center', va='center', fontsize=10.5)
    save(fig, '20b-computational-graph', 'A computational graph with slopes from the backward pass')


def finite_differences():
    f = lambda x: np.exp(x) * np.sin(x)
    g = lambda x: np.exp(x) * (np.sin(x) + np.cos(x))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    hs = np.logspace(-14, 0, 113)
    for dt, c, name in ((np.float32, CYAN_T, '32-bit numbers'), (np.float64, PLUM, '64-bit numbers')):
        x = dt(1)
        err = []
        for h in hs:
            hi, lo = dt(x + dt(h)), dt(x - dt(h))
            err.append(abs((f(hi) - f(lo)) / (2 * dt(h)) - g(1.)) / abs(g(1.)))
        err = np.array(err, float)
        ax.loglog(hs, np.maximum(err, 1e-13), color=c, lw=2, label=name)
        for e in (1e-1, 1e-3, 1e-5, 1e-7, 1e-10):
            print(name, 'h', e, 'rel err %.1e' % err[np.abs(np.log10(hs) - np.log10(e)).argmin()])
        print(name, 'best', hs[err.argmin()], err.min())
    ax.set(xlabel='nudge size $h$', ylabel='relative error of the slope')
    ax.legend(frameon=False, loc='lower left')
    save(fig, '20b-finite-difference-error', 'Error of a nudged slope by nudge size')


def checkpoints():
    n = 64
    k = np.arange(1, 65)
    mem = k + np.ceil(n / k)
    print('segments 1, 4, 8, 16, 64:', [int(mem[i - 1]) for i in (1, 4, 8, 16, 64)])


if __name__ == '__main__':
    graph(); finite_differences(); checkpoints()
