"""Chapter 10 figures and numbers: the PPO objective, and PPO against REINFORCE on CartPole."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *
from rl_fundamentals_policy_gradients import reinforce


def ppo(env_id, seed, total, n_envs=8, horizon=256, epochs=10, mb=256, gamma=.99, lam=.95, clip=.2, lr=1e-3, ent=0., use_clip=True):
    envs = gym.make_vec(env_id, num_envs=n_envs, vectorization_mode='sync',
                        vector_kwargs=dict(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    d = envs.single_observation_space.shape[0]; disc = hasattr(envs.single_action_space, 'n')
    k = envs.single_action_space.n if disc else envs.single_action_space.shape[0]
    scale = 1. if disc else float(envs.single_action_space.high[0])
    mk = lambda o: nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))
    pi, vf = mk(k), mk(1); logstd = nn.Parameter(torch.zeros(k))
    opt = torch.optim.Adam([*pi.parameters(), *vf.parameters(), logstd], lr)
    dist = lambda o: torch.distributions.Categorical(logits=pi(o)) if disc else torch.distributions.Independent(torch.distributions.Normal(pi(o), logstd.exp()), 1)
    o, _ = envs.reset(seed=seed); ep = np.zeros(n_envs); xs, ys, recent, steps = [], [], [], 0
    rs = 1. if disc else .1
    while steps < total:
        B = {x: [] for x in 'oalrvdb'}
        for _ in range(horizon):
            ot = torch.as_tensor(o, dtype=torch.float32)
            with torch.no_grad(): D = dist(ot); a = D.sample(); l = D.log_prob(a); v = vf(ot)[:, 0]
            act = a.numpy() if disc else np.clip(a.numpy() * scale, -scale, scale)
            o2, r, te, tr, info = envs.step(act); ep += r; done = te | tr
            boot = np.zeros(n_envs)
            if tr.any():
                for i in np.where(tr & ~te)[0]:
                    with torch.no_grad(): boot[i] = vf(torch.as_tensor(info['final_obs'][i], dtype=torch.float32))[0]
            for x, y in zip('oalrvdb', (ot, a, l, r * rs, v.numpy(), done, boot)): B[x].append(y)
            for i in np.where(done)[0]: recent.append(ep[i]); ep[i] = 0
            o = o2
        steps += n_envs * horizon
        with torch.no_grad(): nv = vf(torch.as_tensor(o, dtype=torch.float32))[:, 0].numpy()
        R, V, Dn, Bo = (np.array(B[x]) for x in 'rvdb'); adv = np.zeros_like(R, dtype=float); run = np.zeros(n_envs)
        for t in reversed(range(horizon)):
            nextv = np.where(Dn[t], Bo[t], nv if t == horizon - 1 else V[t + 1])
            run = R[t] + gamma * nextv - V[t] + gamma * lam * (1 - Dn[t]) * run; adv[t] = run
        ob, ac, lo = (torch.cat(B[x]) for x in 'oal'); ad = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        ret = ad + torch.as_tensor(V.reshape(-1), dtype=torch.float32)
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(len(ad)), len(ad) // mb):
                A = ad[idx]; A = (A - A.mean()) / (A.std() + 1e-8); D = dist(ob[idx]); ratio = (D.log_prob(ac[idx]) - lo[idx]).exp()
                surr = torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A) if use_clip else ratio * A
                loss = -surr.mean() + .5 * ((vf(ob[idx])[:, 0] - ret[idx]) ** 2).mean() - ent * D.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), logstd], .5); opt.step()
        if recent: xs.append(steps); ys.append(np.mean(recent[-20:]))
    return xs, ys


def clip_plot():
    r = np.linspace(.4, 1.6, 300); fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, A, n in zip(axs, (1, -1), ('Positive advantage', 'Negative advantage')):
        ax.plot(r, r * A, color=GREY, ls='--', lw=1.6, label='unclipped'); ax.plot(r, np.minimum(r * A, np.clip(r, .8, 1.2) * A), color=PLUM, lw=2.4, label='PPO objective')
        ax.axvline(1, color=MUTED, lw=.8, ls=':'); ax.set(title=n, xlabel='probability ratio, new over old')
    axs[0].set_ylabel('contribution to the objective'); axs[0].legend(frameon=False)
    save(fig, '19i-ppo-objective', 'The PPO objective for one action')


def compare():
    jobs = [(ppo, ('CartPole-v1', s, 100_000)) for s in range(6)] + [(reinforce, ('baseline', s, 100_000)) for s in range(6)] \
        + [(ppo, ('CartPole-v1', s, 100_000, 8, 256, 10, 256, .99, .95, .2, 1e-3, 0., False)) for s in range(6)]
    out = run_jobs(jobs); grid = np.linspace(4000, 100_000, 100); fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, c, n in ((0, PLUM, 'PPO'), (2, ROSE, 'PPO without clipping'), (1, GREY, 'REINFORCE with a baseline')):
        r = on_grid(out[6 * i:6 * i + 6], grid); band(ax, grid / 1000, r, c, n)
        print(n, {k: r.mean(0)[np.argmin(abs(grid - k))].round() for k in (2e4, 4e4, 6e4, 1e5)}, r[:, -1].round())
    ax.legend(frameon=False, loc='lower right'); ax.set(xlabel='environment steps, thousands', ylabel='steps balanced per episode', ylim=(0, 520))
    save(fig, '19i-ppo-and-reinforce', 'PPO and REINFORCE on CartPole')


if __name__ == '__main__':
    clip_plot(); compare()
