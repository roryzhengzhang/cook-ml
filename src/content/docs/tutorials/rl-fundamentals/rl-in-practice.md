---
title: "RL in Practice"
description: "Making RL work on a real problem: framing, choosing a method, debugging, seeds and statistics, and evaluation before deployment."
sidebar:
  order: 18
  label: "RL in Practice"
lastUpdated: 2026-12-31
---

RL code fails quietly. A bug in a classifier can hide too, but there you usually know roughly what score to expect. An RL agent with a bug often learns something, just more slowly and a bit worse, and there's no way to know from the curve alone whether the cause is the code, the settings or the problem itself.

Most of the work in a real project goes into the parts around the algorithm. This chapter covers them in the order they come up, from deciding whether RL is the right tool to deciding whether the result can be trusted.

## Deciding on RL

RL is the expensive option, and a simpler tool often does the job. Before starting, it helps to know which feature of the problem calls for it.

| Situation | Reasonable first tool |
| --- | --- |
| Decisions don't affect future situations | A [contextual bandit](/tutorials/rl-fundamentals/multi-armed-bandits/#contextual-bandits) or supervised learning |
| The dynamics are known and simple | Classical control or planning |
| Good demonstrations exist and matching them is fine | [Behavior cloning](/tutorials/rl-fundamentals/imitation-learning/#behavior-cloning) |
| Actions have delayed effects, and results can be scored | RL |

Even in the last case, the agent needs somewhere to practice. That means a simulator, a cheap real system, or a [log with good coverage](/tutorials/rl-fundamentals/offline-rl/#choosing-an-offline-method). If none of them exists, building one is the actual project.

## Framing the problem

Design choices made before any training often matter more than the algorithm.

- **Observations** should contain what a person would need to make the decision. Scale them to similar ranges, just as in [supervised learning](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling).
- **Actions** should be at a sensible level. Choosing a target speed for a wheel is easier to learn than choosing its voltage a thousand times a second.
- **Rewards** should follow the real outcome, with any hints kept small. Log each part of the reward separately, or you won't see which part the agent is exploiting.
- **Episodes** should be as short as the task allows. If one decision covers several frames, the agent has fewer choices to get right.

A random policy and a simple hand-written one should be scored before training starts. They show what the numbers mean, and it's surprisingly common for the hand-written one to win for a long time.

## Choosing a method

A few questions about the problem narrow the options quickly.

| Question | If yes |
| --- | --- |
| Is there only a fixed log of data? | [Offline RL](/tutorials/rl-fundamentals/offline-rl/), or cloning if the data is good |
| Is simulation fast and parallel? | [PPO](/tutorials/rl-fundamentals/ppo/) |
| Are steps expensive and actions continuous? | [SAC](/tutorials/rl-fundamentals/continuous-control/#soft-actor-critic), or a [model-based method](/tutorials/rl-fundamentals/model-based-rl/) if the dynamics are simple |
| Are there only a few discrete actions? | [DQN](/tutorials/rl-fundamentals/deep-q-networks/) with the usual improvements, or PPO |
| Is the reward something only people can judge? | [Preference learning](/tutorials/rl-fundamentals/reward-learning/#learning-from-preferences), then PPO or DPO |
| Is the reward very sparse? | Demonstrations or a curriculum before anything else |

Using a tested library is wise for a first attempt. Writing an algorithm yourself is a great way to understand it and a poor way to find out whether your problem is solvable, since a failure could then come from either one.

## Debugging an agent

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/rl-in-practice/#debugging-an-agent" data-from="A good first step" data-to="there&#x27;s no point going further.">How can you tell a bug in the algorithm from a problem that is too hard?</p>
</aside>

Since bugs hide so well, testing has to be deliberate. A good first step is to run the code on something tiny that is known to be solvable, such as CartPole, which a good PPO implementation solves in minutes. Compare your score with published results for the same algorithm and the same number of steps. If yours is far below, the problem is in the code or the settings, and there's no point going further.

Then make the real problem easier until the agent succeeds, and add the difficulty back one piece at a time. Start near the goal, remove the randomness, or give it the true state in place of an image. The step where it breaks tells you where to look.

Some numbers are more informative than the reward curve.

| What to watch | What it can mean |
| --- | --- |
| Q-values far above any possible return | Divergence, or a missing terminal flag |
| Entropy falling to zero early | The policy stopped exploring |
| KL divergence jumping between updates | Steps that are too large |
| The critic explains none of the variation in returns | The advantages are mostly noise |
| Reward going up while behavior looks wrong | Reward hacking |

The first row has an easy check. With a discount $\gamma$ and rewards between $-r_{\max}$ and $r_{\max}$, no return can be larger in size than $r_{\max}/(1-\gamma)$. The runaway DQN in [Deep Q-Networks](/tutorials/rl-fundamentals/deep-q-networks/#what-each-part-contributes) passed that limit by a factor of more than a million.

Above all, watch the agent. A few videos often show the problem right away.

Some mistakes show up again and again. Time limits get treated as true endings. The environment resets itself and the first observation of the new episode is stored as the last one of the old. Old log probabilities are recomputed after an update. Rewards get normalized in training and then reported in the normalized scale.

## Seeds and statistics

RL results vary a lot between runs that differ only in their random seed. Initial weights, early exploration and the environment all depend on it, and small early differences grow, because the policy decides what data comes next.

To see how misleading this can be, we trained the REINFORCE agent with reward to go from [Policy Gradients](/tutorials/rl-fundamentals/policy-gradients/#reinforce-on-cartpole) on CartPole 40 times, changing only the seed.

![The same algorithm with different seeds](/images/rl-fundamentals/19q-seed-variation.png)

We trained each agent for 60,000 steps and scored it by its average over the last 6,500 or so. The scores ranged from 84 to 419 steps of balance out of 500, with a mean of 247. The agents were still improving at that point, so the spread is wider than it would be after full training. We then split the runs into random groups and compared the groups, as one might compare two algorithms. Any gap we find is pure chance, since both groups ran the same code. The typical gap in the table is the median, as a share of the overall mean.

| Seeds per group | Typical gap between groups | Chance of a gap over 20% |
| --- | --- | --- |
| 1 | 36% | 72% |
| 3 | 20% | 50% |
| 5 | 15% | 38% |
| 10 | 11% | 21% |
| 20 | 8% | 7% |

With three seeds each, half of all comparisons show a gap of more than 20% between two copies of the same algorithm. In about half of those, the copy we happen to call the new method comes out ahead, and we could report a "20% improvement" that doesn't exist. A paper called [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560) raised this problem, and [later work](https://arxiv.org/abs/2108.13264) recommends reporting intervals and robust averages.

In practice this means running as many seeds as you can afford, showing all of them or an interval, and never reporting the best one. Both methods in a comparison deserve the same tuning effort. For example, a new method tuned for a week will beat a baseline left on its default settings. That says nothing about the method.

A **bootstrap interval** is a simple way to show the uncertainty. The name has nothing to do with the bootstrapping in TD learning. To compute one, we draw a new set of runs from the ones we have, with repeats allowed, take the mean, and do this many times. The range that holds the middle 95% of those means is the interval.

```python
import numpy as np

def bootstrap_interval(scores, repeats=10_000, seed=0):
    rng = np.random.default_rng(seed)
    samples = rng.choice(scores, size=(repeats, len(scores)))
    return np.percentile(samples.mean(axis=1), [2.5, 97.5])

low, high = bootstrap_interval([84, 192, 251, 306, 419])
print(round(low), round(high))   # 151 351
```

We picked five of the 40 scores, from the lowest to the highest, to have something to work with. Their mean is 250, and the interval says the true average could plausibly be anywhere from about 151 to 351. With so few runs even that interval tends to be too narrow.

## Evaluation and deployment

The score during training isn't the score you want. It includes exploration, and it's measured on the situations the agent practiced in. Evaluate separately, with exploration off if the final policy won't explore, and on starting conditions it hasn't seen.

An average also hides the failures that matter most. For example, a delivery robot that succeeds 98% of the time and drives into a pond the other 2% isn't a 98% success. Look at the worst cases and at each kind of situation on its own.

Moving to the real system works best in stages. Let the policy make suggestions while the current system stays in control, and compare the two. Then give it limited authority with hard safety limits outside the policy, such as a speed cap enforced by separate code. A penalty in the reward only discourages a behavior. A limit in the code prevents it.

The world will keep changing after that. For example, customers react to new prices and parts wear down. Keep logging states, actions, the probability of each action and the outcomes. Those logs show when performance drifts, and they're the dataset for the next version.

## Where to go next

This tutorial has followed the main line of the field and left out a good deal. Settings with several agents that learn at the same time, formal guarantees about learning speed, and safe exploration all have a literature of their own.

*[Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)* by Sutton and Barto remains the standard text on the foundations in the first five chapters. Kevin Murphy's [overview](https://arxiv.org/abs/2412.05265) is a compact and current reference for the deep methods, and [*Reinforcement Learning: Theory and Algorithms*](https://rltheorybook.github.io/) covers the mathematics. For lectures, Stanford's [CS224R](https://cs224r.stanford.edu/) and Berkeley's [CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) publish their course material. On this site, [Training Tool-Using Agent With RL](/tutorials/rl-for-llm-agents/) applies these ideas to a language model from start to finish.

## Key takeaways

- RL is worth its cost when actions have delayed effects, outcomes can be scored, and there's somewhere to practice.
- Observations, actions, rewards and episode length often matter more than the algorithm.
- Test on a tiny solvable problem first, then add difficulty one step at a time.
- Identical algorithms can look 20% apart with a handful of seeds. Run many, and report intervals.
- Evaluate without exploration, on new situations, with attention to the worst cases.
- Safety limits belong in separate code that the policy can't override.

Most of what you'll read about RL from here on combines pieces from these chapters. Checking which pieces a new method uses is a good way to start understanding it.
