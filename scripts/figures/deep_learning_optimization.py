"""Figures for Deep Learning Fundamentals, chapter 3 (Optimization)."""
from deep_learning_style import *


def paths():
    H = np.array([1., 30.])
    f = lambda p: .5 * (H * p ** 2).sum(-1)
    def run(kind, lr, n=60):
        p = np.array([-9., 1.6]); v = np.zeros(2); s = np.zeros(2); out = [p.copy()]
        for t in range(1, n + 1):
            g = H * p
            if kind == 'sgd':
                p = p - lr * g
            elif kind == 'momentum':
                v = .8 * v + g; p = p - lr * v
            else:
                v = .9 * v + .1 * g; s = .99 * s + .01 * g * g
                p = p - lr * (v / (1 - .9 ** t)) / (np.sqrt(s / (1 - .99 ** t)) + 1e-8)
            out.append(p.copy())
        return np.array(out)
    runs = [('Gradient descent', run('sgd', .06), PLUM), ('Momentum', run('momentum', .03), SAGE), ('Adam', run('adam', .6), CYAN_T)]
    a, b = np.meshgrid(np.linspace(-10, 4, 300), np.linspace(-2.4, 2.4, 200))
    z = .5 * (a ** 2 + 30 * b ** 2)
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.7), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    for ax, (name, P, c) in zip(axs, runs):
        ax.contour(a, b, z, levels=[1, 5, 15, 35, 70], colors=GREY, linewidths=.7)
        ax.plot(*P[:31].T, '-o', color=c, ms=3, lw=1.3)
        ax.plot(0, 0, '*', color=INK, ms=10)
        ax.set(title=name, xlabel='$w_1$', xlim=(-10, 4), ylim=(-2.4, 2.4))
        axs[3].semilogy(f(P), color=c, lw=2, label=name)
        print(name, 'loss at 10, 30, 60', [float('%.3g' % f(P)[i]) for i in (0, 10, 30, 60)])
    axs[0].set_ylabel('$w_2$')
    axs[3].set(title='Loss', xlabel='step'); axs[3].legend(frameon=False, fontsize=9)
    save(fig, '20c-optimizer-paths', 'Thirty steps in a narrow valley')


def net():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))


def noise():
    X, y = digits(); X, y = X[:1400], y[:1400]
    torch.manual_seed(0)
    m = net()
    def grad(i):
        m.zero_grad(); CE(m(X[i]), y[i]).backward()
        return torch.cat([p.grad.flatten() for p in m.parameters()])
    full = grad(torch.arange(1400))
    print('full grad norm', full.norm().item())
    for B in (1, 4, 16, 64, 256):
        d = torch.stack([grad(torch.randint(1400, (B,))) - full for _ in range(300)])
        print('batch', B, 'typical error relative to gradient %.2f' % (d.pow(2).sum(1).mean().sqrt() / full.norm()))


def sched_run(kind, seed, steps=1500):
    X, y = digits(); X, y = X[:1400], y[:1400].clone()
    g = torch.Generator().manual_seed(5)
    flip = torch.rand(1400, generator=g) < .1         # one label in ten is wrong, so noise never vanishes
    y[flip] = torch.randint(10, (int(flip.sum()),), generator=g)
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Flatten(), nn.Linear(64, 10)); opt = torch.optim.SGD(m.parameters(), 1.)
    out = []
    for t in range(steps):
        lr = {'large': 1., 'small': .05, 'cosine': .5 * (1 + np.cos(np.pi * t / steps))}[kind]
        opt.param_groups[0]['lr'] = lr
        i = torch.randint(1400, (16,))
        opt.zero_grad(); CE(m(X[i]), y[i]).backward(); opt.step()
        if t % 10 == 9:
            with torch.no_grad():
                out.append(CE(m(X), y).item())
    return out


def schedules():
    kinds = ('large', 'small', 'cosine')
    R = np.array(run_jobs([(sched_run, (k, s)) for k in kinds for s in range(8)])).reshape(3, 8, -1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(1000)
    warm = np.minimum(t / 100, 1)
    axs[0].plot(t, np.where(t < 100, warm, .5 * (1 + np.cos(np.pi * (t - 100) / 900))), color=PLUM, lw=2.2, label='warmup, then cosine')
    axs[0].plot(t, np.select([t < 400, t < 750], [1, .1], .01), color=SAGE, lw=2.2, label='step decay')
    axs[0].plot(t, np.where(t < 100, warm, 1 - (t - 100) / 900), color=CYAN_T, lw=2.2, ls='--', label='warmup, then linear')
    axs[0].set(title='Common schedules', xlabel='step', ylabel='learning rate, share of peak', ylim=(0, 1.32)); axs[0].legend(frameon=False, loc='upper right', fontsize=9)
    s = np.arange(10, 1501, 10)
    for r, c, lab in zip(R, (ROSE_T, SAGE, PLUM), ('constant 1.0', 'constant 0.05', 'cosine from 1.0')):
        m = r.mean(0); axs[1].plot(s, m, color=c, lw=1.8, label=lab)
        print(lab, 'loss at 100, 500, 1500 (last 10 evals)', m[9].round(3), m[49].round(3), m[-10:].mean().round(3))
    axs[1].set(title='Loss with noisy gradients', xlabel='step', ylabel='training loss', ylim=(.4, 1.6)); axs[1].legend(frameon=False)
    save(fig, '20c-learning-rate-schedules', 'Learning rate schedules')


if __name__ == '__main__':
    paths(); noise(); schedules()
