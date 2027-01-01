"""Chapter 17 figures and numbers: hindsight relabeling on the bit flipping task."""
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *


def flip(n, her, seed, rounds=150, per=16):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); mk = lambda: nn.Sequential(nn.Linear(2 * n, 256), nn.ReLU(), nn.Linear(256, n)); q, qt = mk(), mk(); qt.load_state_dict(q.state_dict()); opt = torch.optim.Adam(q.parameters(), 1e-3); buf, score = [], []

    def act(s, g, eps):
        with torch.no_grad(): a = q(torch.as_tensor(np.concatenate([s, g], 1), dtype=torch.float32)).argmax(1).numpy()
        return np.where(rng.random(len(s)) < eps, rng.integers(n, size=len(s)), a)

    def play(k, eps):
        s, g = rng.integers(2, size=(k, n)), rng.integers(2, size=(k, n)); S, A = [s.copy()], []
        for _ in range(n): a = act(s, g, eps); s = s.copy(); s[np.arange(k), a] ^= 1; S.append(s); A.append(a)
        return np.array(S), np.array(A), g
    for r in range(rounds):
        S, A, g = play(per, .2)
        for e in range(per):
            for t in range(n):
                goals = [g[e]] + ([S[rng.integers(t + 1, n + 1), e] for _ in range(4)] if her else [])
                for h in goals: buf.append(np.r_[S[t, e], h, A[t, e], float((S[t + 1, e] == h).all()), S[t + 1, e]])
        buf = buf[-100_000:]; B = np.array(buf, np.float32)
        for _ in range(40):
            b = torch.as_tensor(B[rng.integers(len(B), size=128)]); s, g_, a, w, s2 = b[:, :n], b[:, n:2 * n], b[:, 2 * n].long(), b[:, 2 * n + 1], b[:, 2 * n + 2:]
            with torch.no_grad(): y = w + .95 * (1 - w) * qt(torch.cat([s2, g_], 1)).max(1).values
            l = ((q(torch.cat([s, g_], 1)).gather(1, a[:, None])[:, 0] - y) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
        if r % 2 == 0: qt.load_state_dict(q.state_dict())
        if r % 10 == 9: S, _, g = play(300, 0.); score.append((S == g).all(-1).any(0).mean())
    return score


if __name__ == '__main__':
    out = np.array(run_jobs([(flip, (n, h, s)) for n in (6, 15) for h in (False, True) for s in range(3)])).reshape(2, 2, 3, -1) * 100; x = 160 * np.arange(1, out.shape[-1] + 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for i, n in enumerate((6, 15)):
        for j, (c, lab) in enumerate(((GREY, 'without relabeling'), (PLUM, 'with hindsight relabeling'))): band(axs[i], x, out[i, j], c, lab); print(n, lab, out[i, j].mean(0).round())
        axs[i].set(title=f'{n} switches', xlabel='episodes of practice', ylim=(-3, 103))
    axs[0].set_ylabel('goals reached, %'); axs[0].legend(frameon=False, loc='lower right', bbox_to_anchor=(1, .12)); save(fig, '19p-hindsight-relabeling', 'Hindsight relabeling on the switch task')
