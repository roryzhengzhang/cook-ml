---
title: "Exploration"
description: "Finding rewards that random behavior never reaches: deep exploration, count bonuses, novelty and prediction error, posterior sampling and the role of demonstrations."
sidebar:
  order: 16
  label: "Exploration"
lastUpdated: 2026-12-31
---

Most of the algorithms in this tutorial quietly assume that the agent runs into some reward early on. They then make the lucky behavior more likely. Without that first reward there is nothing to reinforce, and even a good algorithm learns nothing.

Random actions work when rewards are frequent or nearby. They fail when success takes a long sequence of correct choices, because random behavior almost never produces long correct sequences. Exploring on purpose means giving the agent a reason to go where it hasn't been.

## Why random actions fail

Adding randomness to each action separately makes an agent jitter in place. Getting somewhere new usually takes many steps in a consistent direction, and independent coin flips tend to cancel out.

A corridor shows how bad it gets. At each position one action moves forward and the other sends the agent back to the start, and the agent doesn't know which is which. The only reward is at the far end. An episode lasts only $n$ moves, just enough to walk a corridor of $n$ positions without a mistake. A random agent therefore needs all $n$ choices to be right, which happens about once in $2^n$ episodes.

![Time to the first reward in a corridor](/images/rl-fundamentals/19o-corridor-exploration.png)

Until the first reward arrives, every estimate is zero and epsilon-greedy has no favorite to be greedy about, so it behaves like the random agent. We ran each agent with 20 seeds. Epsilon-greedy needed a median of 10 episodes for a corridor of length 4 and 686 for length 10. At length 12, 11 of the 20 runs found nothing within 3,000 episodes, and at length 20 none of them found it. An agent that keeps track of where it has been needed 8 episodes for length 10 and 24 for length 30. The first curve grows exponentially with the length, and the second grows roughly in proportion to it.

The problem here is different from the one in [bandits](/tutorials/rl-fundamentals/multi-armed-bandits/). In a bandit, every arm is one pull away. In a corridor the agent has to plan several steps just to reach the thing it's uncertain about. Exploring with a plan that spans many steps is called **deep exploration**.

## Count bonuses

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/exploration/#count-bonuses" data-from="An action tried many times" data-to="can plan toward it.">Why does a count bonus need to be part of the value function?</p>
</aside>

In bandits we handled uncertainty by adding [a bonus that shrinks with experience](/tutorials/rl-fundamentals/multi-armed-bandits/#upper-confidence-bounds). The same idea works in an MDP if the bonus is added to the reward.

$$
r^+(s, a) = r(s, a) + \frac{c}{\sqrt{N(s, a)}}
$$

Here $N(s, a)$ counts how often the action was tried in that state, and $c$ sets the size of the bonus. An action tried many times adds almost nothing, and one never tried is treated as the best thing possible. Because the bonus is a reward, it enters the value function and is passed back from later states to earlier ones. For example, an unexplored region ten steps away raises the value of the first step toward it, so the agent can plan toward it.

That is what the better agent in the figure does. It records the transitions it has seen and runs [value iteration](/tutorials/rl-fundamentals/dynamic-programming/#value-iteration) on them with the bonus included. Once every action has been tried enough, the bonuses fade and only the real reward is left.

In this corridor nearly all the work is done by the way untried actions are handled. The code below gives them a value of 100, far more than anything else is worth. Every move here has a fixed result, so one try tells the agent everything, and setting $c$ to zero gives the same curve. The shrinking part of the bonus matters when results are random and an action has to be tried several times.

```python
import numpy as np

def episodes_to_goal(n, seed=0, c=0.1, gamma=0.99):
    rng = np.random.default_rng(seed)
    forward = rng.integers(2, size=n)                       # hidden from the agent
    next_state = np.zeros((n, 2), int)
    next_state[np.arange(n), forward] = np.arange(n) + 1
    visits = np.zeros((n, 2))

    for episode in range(1, 10_000):
        V = np.zeros(n + 1)
        for _ in range(300):
            bonus = c / np.sqrt(np.maximum(visits, 1))
            Q = np.where(visits > 0, bonus + gamma * V[next_state], 100.0)
            V[:n] = Q.max(axis=1)
        s = 0
        for _ in range(n):
            a = rng.choice(np.flatnonzero(Q[s] == Q[s].max()))
            visits[s, a] += 1
            s = next_state[s, a]
            if s == n:
                return episode

print(episodes_to_goal(20) < 50)   # True
```

## Novelty in large state spaces

Counting stops working when no state is ever seen twice. With camera images, for instance, two views of the same hallway differ in thousands of pixels, so every count would be 1. We need a stand-in that says how familiar something is.

[Pseudo-counts](https://arxiv.org/abs/1606.01868) use a density model, which says how likely a given state is, based on the states seen so far. If seeing a state once more barely changes its predicted likelihood, the state must already be familiar, and it gets a high count. Similar states then share their familiarity.

[Random network distillation](https://arxiv.org/abs/1810.12894) is simpler. It takes a network with random weights that never change and trains a second network to imitate its output on the states the agent visits. Where the agent has been often, the imitation is good. Somewhere new it's poor, and the size of the error serves as the bonus.

## Prediction error and curiosity

Another natural signal is surprise. If the agent has a [model of the environment](/tutorials/rl-fundamentals/model-based-rl/#learning-a-model), it can reward itself for reaching places where the model predicts badly. This pulls it toward whatever it doesn't understand yet and is often called **curiosity**.

Some things can't be predicted no matter how long you study them, such as the static on a television. An agent rewarded for surprise can get stuck in front of it, since each frame is new and unpredictable. This is known as the **noisy TV problem**. One answer is to reward disagreement within an [ensemble](/tutorials/rl-fundamentals/model-based-rl/#model-uncertainty) in place of the error itself. All members eventually agree that the static is unpredictable, and the disagreement goes away.

Any bonus also changes the objective. An agent with too large a bonus may prefer sightseeing to doing its job. The bonus is usually made to fade, or one policy explores and another is trained on the real reward alone.

## Posterior sampling

[Thompson sampling](/tutorials/rl-fundamentals/multi-armed-bandits/#thompson-sampling) extends to sequential problems in an appealing way. The agent keeps a distribution over how the world might work, or over possible Q-functions. At the start of each episode it draws one and acts as if it were true for the whole episode.

Sticking with one guess is what makes this different from adding noise at each step. For example, if the sampled Q-function says there's something good at the end of the corridor, the agent walks all the way there and finds out. Independent noise at each step would change its mind halfway.

Exact posteriors are out of reach for neural networks. [Bootstrapped DQN](https://arxiv.org/abs/1602.04621) approximates one with several output layers, called heads, each trained on a different random part of the data. One head is picked at random at the start of each episode and is in charge until it ends. The name comes from the statistical bootstrap, which resamples data, and has nothing to do with bootstrapping from the next state's value.

## Easier ways to find reward

Clever exploration is a last resort in a lot of practical work. Often it's easier to change the problem so that less of it is needed.

- **Demonstrations** put the agent near the reward from the beginning. A few successful examples in the replay buffer, or a policy pretrained by [cloning](/tutorials/rl-fundamentals/imitation-learning/#behavior-cloning), can replace millions of random steps.
- **Curricula** begin with easy versions of the task. The robot starts with its hand almost touching the door handle and is moved further back as it improves.
- **Reset points** let the agent restart from interesting states it has already reached, when the simulator allows it.
- **Pretrained models** bring sensible behavior with them. A language model asked to fix a bug doesn't start by typing random characters.

The last point explains why RL on language models can work with one reward at the end of a long answer. The model already solves some of the problems some of the time. When it solves none of them, the same difficulty is back in full.

## Key takeaways

- Independent random actions take exponentially long to find a reward that needs a long correct sequence.
- Bonuses for rarely tried actions work best when they pass through the value function, so the agent can plan toward what it hasn't seen.
- In large state spaces, novelty is estimated by density models or by prediction errors.
- Curiosity can get stuck on things that are random. Rewarding disagreement between models helps with this.
- Demonstrations, curricula and pretraining are often the cheapest way around an exploration problem.

Exploring is also easier when the agent can learn from reaching the wrong place, which is possible once it's told which place to aim for.
