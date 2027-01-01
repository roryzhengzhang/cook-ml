"""Figures for Deep Learning Fundamentals, chapter 12 (Graph Neural Networks)."""
from deep_learning_style import *


def worked():
    """One round of averaging on a five-node graph with one number per node."""
    E = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)]; h = np.array([1., 2., 6., 0., 4.]); A = np.eye(5)
    for a, b in E: A[a, b] = A[b, a] = 1
    P = A / A.sum(1, keepdims=True); h1 = P @ h; print('after 1 round', h1.round(2), 'after 2', (P @ h1).round(2), 'after 30', (np.linalg.matrix_power(P, 30) @ h).round(2))
    pos = np.array([(0, 1.6), (0, 0), (1.5, .8), (3.1, .8), (4.5, .8)]); fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, v, t in ((axs[0], h, 'Before'), (axs[1], h1, 'After one round')):
        for a, b in E: ax.plot(*pos[[a, b]].T, color=GREY, lw=1.8, zorder=1)
        for i, (x, y) in enumerate(pos):
            hot = i in (0, 1, 2, 3); ax.scatter(x, y, s=1150, color=TINT['plum'], edgecolor=ROSE_T if i == 2 else PLUM, lw=2.6 if i == 2 else 1.4, zorder=2); ax.text(x, y, f'{v[i]:.3g}', ha='center', va='center', fontsize=12); ax.text(x, y + (.5 if i == 0 else -.5), 'ABCDE'[i], ha='center', va='center', color=MUTED, fontsize=10)
        ax.set(xlim=(-.6, 5.1), ylim=(-.8, 2.4)); ax.axis('off'); ax.set_title(t, fontsize=11.5)
    save(fig, '20l-one-round-of-averaging', 'One round of message passing with plain averages')


def data(seed, n=600, k=3):
    r = np.random.default_rng(seed); y = np.repeat(np.arange(k), n // k); p = np.where(y[:, None] == y, .03, .004); U = np.triu(r.random((n, n)) < p, 1); A = (U | U.T).astype('float32'); mu = np.eye(k, 16) * 1.2; X = mu[y] + r.normal(0, 1, (n, 16)); i = r.permutation(n); return torch.tensor(A), torch.tensor(X, dtype=torch.float32), torch.tensor(y), i[:60], i[60:160], i[160:]


def run(depth, graph, residual, seed):
    A, X, y, tr, va, te = data(seed); n = len(y); S = A + torch.eye(n); d = S.sum(1) ** -.5; P = d[:, None] * S * d if graph else torch.eye(n); torch.manual_seed(seed); w = 32
    Ls = nn.ModuleList([nn.Linear(16 if i == 0 else w, w) for i in range(depth)]); out = nn.Linear(w, 3); drop = nn.Dropout(.5); opt = torch.optim.Adam([*Ls.parameters(), *out.parameters()], .01, weight_decay=5e-4); best = (0, 0, 0)
    def f(train):
        h = X
        for i, l in enumerate(Ls):
            m = torch.relu(P @ l(drop(h) if train else h)); h = h + m if residual and i else m
        return out(h), h
    for t in range(200):
        opt.zero_grad(); CE(f(True)[0][tr], y[tr]).backward(); opt.step()
        if t % 5 == 4:
            with torch.no_grad():
                o, h = f(False); v = accuracy(o[va], y[va])
                if v >= best[0]: c = nn.functional.normalize(h - 0, dim=1); best = (v, accuracy(o[te], y[te]), (c @ c.T).mean().item())
    return best[1:]


def depth():
    D = (1, 2, 4, 8, 16); S = 6; conf = [('features only', False, False, GREY), ('GCN', True, False, PLUM), ('GCN with residuals', True, True, SAGE)]
    R = np.array(run_jobs([(run, (d, g, r, s)) for _, g, r, _ in conf for d in D for s in range(S)], 8)).reshape(3, 5, S, 2); A = data(0)[0]; y = data(0)[2]
    same = (A * (y[:, None] == y)).sum() / A.sum(); print('average neighbors', A.sum(1).mean().item(), 'share of edges within group', same.item())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (n, *_, c), r in zip(conf, R): ax.plot(range(5), 100 * r[..., 0].mean(1), '-o', color=c, lw=2, label=n); print(n, dict(zip(D, r[..., 0].mean(1).round(3))), 'cosine', r[..., 1].mean(1).round(2))
    ax.set_xticks(range(5), D); ax.set(xlabel='number of layers', ylabel='test accuracy (%)', ylim=(30, 101)); ax.axhline(33.3, color=GREY, ls=':'); ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, .08)); save(fig, '20l-depth-and-oversmoothing', 'Node classification by network depth')


if __name__ == '__main__':
    worked(); depth()
