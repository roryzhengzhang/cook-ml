"""Figures for Deep Learning Fundamentals, chapter 10 (Recurrent Networks)."""
from deep_learning_style import *


def unrolled():
    fig, ax = canvas(11, 4, (10.5, 3.9))
    for i, (w, o) in enumerate((('the', 'cat'), ('cat', 'sat'), ('sat', 'on'), ('on', 'the'))):
        x = 1.5 + 2.4 * i; box(ax, (x, .2), 1.3, .55, f'“{w}”', TINT['grey']); box(ax, (x, 1.55), 1.3, .7, f'$h_{i + 1}$', TINT['plum'], fs=14); box(ax, (x, 3.1), 1.3, .55, f'“{o}”?', TINT['sage'])
        arrow(ax, (x + .65, .77), (x + .65, 1.53)); arrow(ax, (x + .65, 2.27), (x + .65, 3.08)); arrow(ax, (x - 1.05 if i else .55, 1.9), (x - .04, 1.9), ROSE_T, lw=2)
        ax.text(x + .82, 1.12, '$U$', color=MUTED); ax.text(x + .82, 2.62, '$V$', color=MUTED); ax.text(x - .55 if i else 1.0, 2.05, '$W$', color=ROSE_T, ha='center')
    ax.text(.3, 1.9, '$h_0$', fontsize=13, ha='center', va='center')
    save(fig, '20j-unrolled-rnn', 'A recurrent network unrolled over four words')


class Net(nn.Module):
    def __init__(self, kind, w=32):
        super().__init__(); self.rnn = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[kind](10, w, batch_first=True); self.out = nn.Linear(w, 8)
        if kind == 'LSTM':
            with torch.no_grad(): self.rnn.bias_hh_l0[w:2 * w] = 1.   # start with the forget gate open

    def forward(self, x): return self.out(self.rnn(x)[0][:, -1])


def batch(n, T):
    """The first symbol is one of 8. Distractors follow, and the network must name the first at the end."""
    y = torch.randint(8, (n,)); ids = torch.randint(8, 9, (n, T)); ids[:, 0] = y; x = nn.functional.one_hot(ids, 10).float(); x[:, 1:, 9] = torch.randn(n, T - 1); return x, y


def recall(kind, T, seed):
    torch.manual_seed(seed); m = Net(kind); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(1200):
        x, y = batch(64, T); loss = CE(m(x), y); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    with torch.no_grad(): x, y = batch(1000, T); return accuracy(m(x), y)


def flow(kind):
    out = []
    for s in range(20):
        torch.manual_seed(s); m = Net(kind); x = torch.randn(16, 60, 10, requires_grad=True); m(x).pow(2).sum().backward(); g = x.grad.pow(2).sum(2).mean(0).sqrt(); out.append((g / g[-1]).flip(0).numpy())
    return np.exp(np.log(np.array(out)).mean(0))


def memory():
    Ts = (5, 10, 20, 40, 80); ks = ('RNN', 'GRU', 'LSTM'); S = 4
    R = np.array(run_jobs([(recall, (k, T, s)) for k in ks for T in Ts for s in range(S)], 8)).reshape(3, 5, S)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    for k, r, c in zip(ks, R, (ROSE_T, CYAN_T, PLUM)):
        g = flow(k); axs[0].semilogy(range(60), g, color=c, lw=2, label=k); print(k, 'gradient 10, 30, 59 steps back', ['%.1e' % g[i] for i in (10, 30, 59)]); print(k, 'recall', dict(zip(Ts, r.mean(1).round(3))), 'seeds at 80', r[-1].round(2))
        axs[1].plot(Ts, 100 * r.mean(1), '-o', color=c, lw=2, label=k); axs[1].fill_between(Ts, 100 * r.min(1), 100 * r.max(1), color=c, alpha=.12, lw=0)
    axs[1].axhline(12.5, color=GREY, ls=':'); axs[1].text(62, 5, 'guessing', color=MUTED, ha='center'); axs[0].legend(frameon=False)
    axs[0].set(title='Gradient reaching earlier inputs', xlabel='steps back', ylabel='size relative to the last step'); axs[1].set(title='Recalling the first symbol', xlabel='sequence length', ylabel='accuracy (%)', ylim=(0, 104), xticks=Ts)
    save(fig, '20j-memory-by-distance', 'Memory in recurrent networks')


if __name__ == '__main__':
    print('0.9^50, 1.1^50', .9 ** 50, 1.1 ** 50); unrolled(); memory()
