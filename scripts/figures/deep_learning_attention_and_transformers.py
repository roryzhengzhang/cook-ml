"""Figures for Deep Learning Fundamentals, chapter 11 (Attention and Transformers)."""
from matplotlib.colors import LinearSegmentedColormap

from deep_learning_style import *

V = 12


class Seq(nn.Module):
    """A GRU encoder and decoder that reverse a string of symbols, with or without attention."""
    def __init__(self, att, w=48):
        super().__init__(); self.att = att; self.e = nn.Embedding(V + 1, w); self.enc = nn.GRU(w, w, batch_first=True, bidirectional=True); self.br = nn.Linear(2 * w, w); self.k = nn.Linear(2 * w, w); self.val = nn.Linear(2 * w, w); self.dec = nn.GRU(w, w, batch_first=True); self.out = nn.Linear(2 * w, V); self.w = w

    def forward(self, x, y):
        H, h = self.enc(self.e(x)); s = torch.tanh(self.br(torch.cat([h[0], h[1]], 1)))
        D, _ = self.dec(self.e(torch.cat([torch.full_like(y[:, :1], V), y[:, :-1]], 1)), s[None])
        A = torch.softmax(D @ self.k(H).transpose(1, 2) / self.w ** .5, -1); c = A @ self.val(H) if self.att else torch.zeros_like(D)
        return self.out(torch.cat([D, c], -1)), A


def train(att, seed):
    torch.manual_seed(seed); m = Seq(att); T = 2500; opt = torch.optim.Adam(m.parameters(), 3e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    for _ in range(T):
        L = int(torch.randint(3, 21, (1,))); x = torch.randint(V, (64, L)); y = x.flip(1); o, _ = m(x, y); loss = CE(o.flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
    acc = []
    with torch.no_grad():
        for L in range(4, 21, 2): x = torch.randint(V, (500, L)); acc.append((m(x, x.flip(1))[0].argmax(-1) == x.flip(1)).float().mean().item())
        torch.manual_seed(3); x = torch.randint(V, (1, 9)); A = m(x, x.flip(1))[1][0].numpy()
    return acc, x[0].numpy(), A, count(m)


def seq2seq():
    R = run_jobs([(train, (a, s)) for a in (False, True) for s in range(4)], 8); Ls = range(4, 21, 2)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for r, c, t in ((R[:4], ROSE_T, 'one summary vector'), (R[4:], PLUM, 'with attention')):
        a = np.array([v[0] for v in r]); axs[0].plot(Ls, 100 * a.mean(0), '-o', color=c, lw=2, label=t); axs[0].fill_between(Ls, 100 * a.min(0), 100 * a.max(0), color=c, alpha=.14, lw=0); print(t, dict(zip(Ls, a.mean(0).round(3))), r[0][3])
    axs[0].set(title='Next-symbol accuracy', xlabel='sequence length', ylabel='accuracy (%)', ylim=(0, 104)); axs[0].legend(frameon=False, loc='lower left')
    _, x, A, _ = R[4]; L = 'ABCDEFGHIJKL'; axs[1].imshow(A, cmap=LinearSegmentedColormap.from_list('v', VIOLET), vmin=0, vmax=1); s = [L[i] for i in x]
    axs[1].set_xticks(range(9), s, color=INK); axs[1].set_yticks(range(9), s[::-1], color=INK); axs[1].set(title='Learned attention weights', xlabel='input symbol', ylabel='output symbol')
    save(fig, '20k-attention-on-reversal', 'Reversing a string with and without attention')


def worked():
    q = np.array([1., 0.]); K = np.array([[1, 0], [0, 1], [1, 1]], float); Vv = np.array([10., 20., 30.]); s = K @ q; a = np.exp(s / 2 ** .5); a /= a.sum(); print('scores', s, 'scaled', (s / 2 ** .5).round(3), 'weights', a.round(3), 'output', (a @ Vv).round(2))


def block():
    fig, ax = canvas(7, 7.2, (6.4, 6.8)); x = 3
    Y = [(.9, 'layer norm', 'grey'), (1.9, 'multi-head attention', 'plum'), (4.0, 'layer norm', 'grey'), (5.0, 'feed-forward network', 'sage')]
    for y, t, c in Y: box(ax, (x - 1.5, y), 3, .6, t, TINT[c])
    for a, b in ((.1, .88), (1.52, 1.88), (2.52, 2.98), (3.42, 3.98), (4.62, 4.98), (5.62, 6.08), (6.52, 7.1)): arrow(ax, (x, a), (x, b))
    for lo, hi in ((.45, 3.2), (3.65, 6.3)):
        ax.add_patch(plt.Circle((x, hi), .2, fc='white', ec=INK, lw=1.3)); ax.text(x, hi - .01, '+', ha='center', va='center', fontsize=14); ax.plot([x, 5.1, 5.1], [lo, lo, hi], color=ROSE_T, lw=1.8); arrow(ax, (5.1, hi), (x + .22, hi), ROSE_T, lw=1.8)
    ax.text(5.3, 1.8, 'moves information\nbetween positions', color=PLUM, va='center', fontsize=10); ax.text(5.3, 5.0, 'works on each\nposition alone', color=SAGE_T, va='center', fontsize=10)
    save(fig, '20k-transformer-block', 'A pre-norm transformer block')


if __name__ == '__main__':
    worked(); block(); print('ViT-B/16 tokens', (224 // 16) ** 2, 'patch values', 16 * 16 * 3, 'pairs', 196 ** 2); seq2seq()
