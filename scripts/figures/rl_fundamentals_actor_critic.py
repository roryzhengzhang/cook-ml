"""Chapter 9 figures and numbers: GAE and the variance of advantage estimates."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from rl_fundamentals_style import *


def gae(rewards, values, last_value, gamma, lam):
    adv, running = np.zeros(len(rewards)), 0.
    values = np.append(values, last_value)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running; adv[t] = running
    return adv



def critic_noise():
    """Random walk with 19 states, +1 at the right end. Each of 60 critics is the true value plus its own fixed error.
    Bias and spread of the GAE advantage at the middle state for each lambda."""
    S, g = 19, 1.; true = np.arange(S + 2) / (S + 1); true[-1] = 0.
    rng = np.random.default_rng(0); lams = np.array([0, .5, .8, .9, .95, .98, 1.]); exact = true[S // 2 + 2] - true[S // 2 + 1]; B, D = [], []
    for _ in range(60):
      err = rng.normal(0, .1, S + 2); err[[0, -1]] = 0; V = true + err; adv = {l: [] for l in lams}
      for _ in range(500):
          path = [S // 2 + 1, S // 2 + 2]                      # the action steps right, then the walk is random
          while 0 < path[-1] < S + 1: path.append(path[-1] + (1 if rng.random() < .5 else -1))
          r = np.zeros(len(path) - 1); r[-1] = float(path[-1] == S + 1)
          for l in lams: adv[l].append(gae(r, V[path[:-1]], 0., g, l)[0] + err[path[0]])
      B.append([np.mean(adv[l]) - exact for l in lams]); D.append([np.var(adv[l]) for l in lams])
    bias = np.sqrt(np.mean(np.square(B), 0)); sd = np.sqrt(np.mean(D, 0))
    print('exact advantage', exact); print('lambda', lams); print('bias', bias.round(3)); print('sd', sd.round(3))
    fig, ax = plt.subplots(figsize=(8, 3.9)); x = range(len(lams))
    ax.plot(x, bias, color=ROSE, marker='o', lw=2.2); ax.plot(x, sd, color=PLUM, marker='o', lw=2.2)
    ax.text(.1, bias[0] + .025, 'error from the critic', color=ROSE_T); ax.text(4.7, sd[5] + .03, 'spread between episodes', color=PLUM, ha='right')
    ax.set_xticks(x, [f'{l:g}' for l in lams]); ax.set(xlabel=r'GAE parameter $\lambda$', ylabel='size of the error', ylim=(0, None))
    save(fig, '19h-gae-bias-and-variance', 'Two sources of error in an advantage estimate')


if __name__ == '__main__':
    r, v = [0, 0, 1], [.5, .6, .8]
    for lam in (0, .5, 1): print('gae lam', lam, gae(r, v, 0, .9, lam).round(4))
    critic_noise()

