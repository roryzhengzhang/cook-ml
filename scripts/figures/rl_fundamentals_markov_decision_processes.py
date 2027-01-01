"""Chapter 2 figures and numbers: the agent loop and discounting."""
import numpy as np
from rl_fundamentals_style import *


def agent_loop():
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.set(xlim=(0, 10), ylim=(0, 4)); ax.axis('off')
    box(ax, (.6, 1.3), 2.6, 1.4, 'Agent\npolicy ' + r'$\pi(a \mid s)$', '#eadcf0')
    box(ax, (6.8, 1.3), 2.6, 1.4, 'Environment\n' + r'$p(s^\prime \mid s, a)$', '#d9ecdd')
    arrow(ax, (3.3, 2.35), (6.7, 2.35), PLUM); arrow(ax, (6.7, 1.65), (3.3, 1.65), SAGE)
    ax.text(5, 2.62, r'action $a_t$', ha='center', color=PLUM, fontsize=11)
    ax.text(5, 1.15, r'reward $r_t$ and next state $s_{t+1}$', ha='center', color=SAGE_T, fontsize=11)
    save(fig, '19b-agent-loop', 'The agent and its environment')


def discounting():
    k = np.arange(0, 101); fig, ax = plt.subplots(figsize=(8, 3.7))
    for g, c, tc in ((.9, ROSE, ROSE_T), (.97, CYAN, CYAN_T), (.99, PLUM, PLUM)):
        ax.plot(k, g ** k, color=c, lw=2.3); i = {.9: 9, .97: 24, .99: 55}[g]
        ax.text(k[i] + 1.5, g ** k[i] + .03, rf'$\gamma = {g}$', color=tc)
        print('gamma', g, 'weight at 10, 100', g ** 10, g ** 100, 'horizon', 1 / (1 - g))
    ax.set(xlabel='steps until the reward arrives', ylabel='weight on the reward', ylim=(0, 1.03), xlim=(0, 100))
    save(fig, '19b-discount-weights', 'Weight on future rewards')


if __name__ == '__main__':
    agent_loop(); discounting()
    r = [-1, -1, -1, 10]
    G = 0
    for x in reversed(r): G = x + .9 * G; print('return', round(G, 4))
