"""Chapter 6 figures and numbers: DQN on CartPole with parts removed."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *


def dqn(seed, replay=True, target=True, total=40_000, gamma=.99, lr=5e-4, sync=200):
    env = gym.make('CartPole-v1'); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    mk = lambda: nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    q, qt = mk(), mk(); qt.load_state_dict(q.state_dict()); opt = torch.optim.Adam(q.parameters(), lr)
    O, O2 = np.zeros((total, 4), np.float32), np.zeros((total, 4), np.float32); A, R_, D = np.zeros(total, int), np.zeros(total, np.float32), np.zeros(total, np.float32)
    o, _ = env.reset(seed=seed); ep, xs, ys, pred = 0, [], [], []
    for t in range(total):
        eps = max(.05, 1 - t / 8000 * .95)
        if rng.random() < eps: a = int(rng.integers(2))
        else:
            with torch.no_grad(): a = int(q(torch.as_tensor(o)).argmax())
        o2, r, term, trunc, _ = env.step(a); O[t], O2[t], A[t], R_[t], D[t] = o, o2, a, r, term; ep += 1; o = o2
        if term or trunc: xs.append(t); ys.append(ep); ep = 0; o, _ = env.reset()
        if t > 1000:
            i = rng.integers(0, t + 1, 64) if replay else np.arange(t - 63, t + 1)
            with torch.no_grad():
                n = torch.as_tensor(O2[i]); y = torch.as_tensor(R_[i]) + gamma * (1 - torch.as_tensor(D[i])) * (qt if target else q)(n).max(1).values
            v = q(torch.as_tensor(O[i])).gather(1, torch.as_tensor(A[i])[:, None])[:, 0]
            loss = nn.functional.smooth_l1_loss(v, y); opt.zero_grad(); loss.backward(); opt.step()
            if t % 100 == 0: pred.append((t, float(v.mean())))
        if t % sync == 0: qt.load_state_dict(q.state_dict())
    ys = np.convolve(ys, np.ones(10) / 10, 'valid') if len(ys) > 10 else np.array(ys)
    return (xs[-len(ys):], ys), np.array(pred)


if __name__ == '__main__':
    V = [('full DQN', True, True, PLUM), ('no target network', True, False, ROSE), ('no replay buffer', False, True, GREY)]
    out = run_jobs([(dqn, (s, r, t)) for _, r, t, _ in V for s in range(5)]); g = np.linspace(2000, 39000, 100)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
    for i, (n, _, _, c) in enumerate(V):
        o = out[5 * i:5 * i + 5]; r = on_grid([x[0] for x in o], g); band(axs[0], g / 1000, r, c, n)
        p = np.array([x[1][:, 1] for x in o]); axs[1].plot(o[0][1][:, 0] / 1000, np.median(p, 0), color=c, lw=2)
        print(n, 'score', {k: r.mean(0)[np.argmin(abs(g - k))].round() for k in (1e4, 2e4, 3e4, 3.9e4)}, r[:, -1].round(), 'Q end', p[:, -1].round(), 'Q max', p.max(1).round())
    axs[0].legend(frameon=False, loc='upper left'); axs[0].set(title='Score', xlabel='environment steps, thousands', ylabel='steps balanced per episode', ylim=(0, 520))
    axs[1].axhline(100, color=MUTED, ls=':', lw=1); axs[1].set_yscale('log'); axs[1].set(title='Predicted value, log scale', xlabel='environment steps, thousands', ylabel='median of mean Q in a batch')
    save(fig, '19f-dqn-parts', 'DQN with and without its stabilizers')
