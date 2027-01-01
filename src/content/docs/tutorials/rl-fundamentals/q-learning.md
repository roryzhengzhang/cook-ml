---
title: "Q-Learning"
description: "Learning to act without a model: action values, Sarsa, Q-learning, on-policy and off-policy learning, and maximization bias."
sidebar:
  order: 5
  label: "Q-Learning"
lastUpdated: 2026-12-31
---

Knowing the value of every state doesn't tell you what to do. To choose an action from state values you'd have to predict where each action leads, and without a model of the environment you can't. The fix is small. If the agent learns the value of each action directly, choosing becomes a matter of looking up the largest number.

The agent then learns and behaves at the same time. It improves its values by acting, and it acts on its values. Two classic algorithms do this. They differ in one term, and that term decides whether an agent can learn from old data.

## Control from experience

[Generalized policy iteration](/tutorials/rl-fundamentals/dynamic-programming/#generalized-policy-iteration) alternates between estimating values and acting greedily on them. Two things have to change before it works from experience alone.

First, we estimate $Q(s, a)$ in place of $V(s)$. The greedy action is then $\arg\max_a Q(s, a)$, and no transition probabilities are needed.

Second, the agent has to keep exploring. An action that is never tried never gets a better estimate. The [epsilon-greedy rule](/tutorials/rl-fundamentals/multi-armed-bandits/#epsilon-greedy) from the bandit chapter carries over unchanged, applied in every state.

## Sarsa

The most direct approach is to apply TD learning to action values. The agent takes action $a$ in state $s$, sees reward $r$ and next state $s'$, then picks its next action $a'$ as it normally would.

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\,\big(r + \gamma Q(s', a') - Q(s, a)\big)
$$

The update uses $s, a, r, s', a'$, and those letters give the algorithm its name, **Sarsa**. It learns the value of the policy it is actually following, exploration included. As $\varepsilon$ slowly goes to zero, that policy approaches the optimal one, provided every state and action keeps being visited and the step sizes shrink suitably.

## The Q-learning update

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/q-learning/#the-q-learning-update" data-from="The agent&#x27;s next move may be an exploratory one" data-to="what the agent goes on to do.">Why does Q-learning use the maximum over next actions when the agent might do something else?</p>
</aside>

The agent's next move may be an exploratory one, chosen at random, and a bad random move drags down Sarsa's value for the current action. That is accurate for an agent that keeps exploring, but it isn't the value we want if the exploring will stop one day. **Q-learning** replaces the action that was taken next with the best one available, no matter what the agent goes on to do.

$$
Q(s, a) \leftarrow Q(s, a) + \alpha\,\big(r + \gamma \max_{a'} Q(s', a') - Q(s, a)\big)
$$

This is a sampled version of [value iteration](/tutorials/rl-fundamentals/dynamic-programming/#value-iteration). It estimates the optimal values directly, even while the agent is behaving in some other way. With a table, the estimates converge to the optimal values if every action keeps being tried in every state and the step sizes shrink suitably. Unlike Sarsa, it doesn't need the exploration to fade out.

### Practice: One update each way

The same experience can produce different updates in the two algorithms. Say $Q(s, a) = 2$, the step costs 1, the discount is 0.9 and the step size is 0.5. In the next state the two actions are valued at 4 and 1, and the agent happens to explore and picks the second.

<details class="cm-steps not-content" data-walkthrough="one-update-each-way">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Q-learning and Sarsa on one transition</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the choice of target changes the update.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>Q-learning uses the best next action. Its target is −1 + 0.9 × 4 = 2.6.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The estimate moves halfway from 2 to 2.6 and becomes 2.3.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Sarsa uses the action that was picked. Its target is −1 + 0.9 × 1 = −0.1.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The estimate moves halfway from 2 to −0.1 and becomes 0.95.</div></li>
</ol>
</details>

One says the action was better than we thought, and the other says it was much worse.

## On-policy and off-policy learning

The gap between those two updates reflects a general distinction. **On-policy** methods learn about the policy that is generating the data. **Off-policy** methods learn about one policy while following another. Sarsa is the first kind and Q-learning the second.

Being off-policy is a big practical advantage. Q-learning can learn from old data, from another agent's data or from a human's, because its target never asks what the data collector would have done next. The data still has to include the actions that matter, since a table learns nothing about an action nobody tried, and a network can only guess from similar cases. Chapters 6, 10 and 12 all depend on reusing data this way.

Learning off-policy does change what is learned. We ran both on the [cliff grid](/tutorials/rl-fundamentals/dynamic-programming/#planning-under-uncertainty) with reliable moves, 10% random exploration and 200 repetitions.

![Sarsa and Q-learning beside a cliff](/images/rl-fundamentals/19e-sarsa-and-q-learning.png)

Q-learning finds the shortest route, right along the edge. That route is optimal for an agent that never stumbles. This one still takes a random step one time in ten, so it keeps falling off during training and averages $-22$ per episode over the last 100 episodes. Sarsa's values include its own clumsiness. It learns a path one row further from the edge and averages $-14$.

Without exploration, Q-learning's route costs 7 and Sarsa's costs 9. Which one is better depends on whether mistakes during learning count. They do for a real robot. In a simulator they're free.

## A Q-learning agent

Most of the code is the environment. The learning itself is the line that updates `Q`.

```python
import numpy as np

ROWS, COLS = 4, 7
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]      # up, right, down, left

def step(state, action):
    r = min(max(state[0] + MOVES[action][0], 0), ROWS - 1)
    c = min(max(state[1] + MOVES[action][1], 0), COLS - 1)
    if r == ROWS - 1 and c == COLS - 1:
        return (r, c), 0.0, True                 # goal
    if r == ROWS - 1 and c > 0:
        return (r, c), -100.0, True              # cliff
    return (r, c), -1.0, False

rng = np.random.default_rng(0)
Q = np.zeros((ROWS, COLS, 4))

for episode in range(2000):
    s, done = (3, 0), False
    while not done:
        a = rng.integers(4) if rng.random() < 0.1 else Q[s].argmax()
        s2, reward, done = step(s, a)
        target = reward if done else reward + Q[s2].max()
        Q[s][a] += 0.1 * (target - Q[s][a])
        s = s2

s, total, done = (3, 0), 0, False
while not done:
    s, reward, done = step(s, Q[s].argmax())
    total += reward
print(total)   # -7.0
```

## Maximization bias

The largest of several noisy estimates is usually too high. Even if each one is right on average, the winner is probably one that got lucky. Imagine ten actions that are all worth exactly 0, each with an estimate that is off by random noise of standard deviation 1. The largest estimate averages 1.54. Q-learning puts this inflated number in its target, and bootstrapping passes it on to earlier states.

**Double Q-learning** separates the two jobs that the maximum does. It keeps two sets of estimates built from different experience, $Q_1$ and $Q_2$. One picks the action and the other says what it is worth.

$$
r + \gamma\, Q_2\big(s', \arg\max_{a'} Q_1(s', a')\big)
$$

This is the target for $Q_1$. On each step a coin flip decides which table gets updated, and the two swap roles when it is $Q_2$'s turn. An action that got lucky in $Q_1$ has no reason to be lucky in $Q_2$. In the example with ten worthless actions, the double estimate averages 0. In general it can lean slightly low, which tends to do less harm.

<details class="cm-collapse" id="expected-sarsa">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Expected Sarsa</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Sarsa's target is noisy partly because of the random choice of $a'$. We know the policy's probabilities, so we can average over that choice and skip the sampling.

$$
r + \gamma \sum_{a'} \pi(a' \mid s')\, Q(s', a')
$$

This is **Expected Sarsa**. It removes one source of noise at the price of a sum over actions. If $\pi$ is the greedy policy, the sum has a single term and the update is exactly Q-learning. If $\pi$ differs from the policy that collected the data, the method is off-policy. Chapter 10 uses the same idea when a learned policy supplies the next action.

</details>

## Key takeaways

- Learning $Q(s, a)$ lets an agent pick actions without a model of the environment.
- Sarsa's target uses the next action it will actually take, so its values include the cost of exploring.
- Q-learning learns about the greedy policy even while it explores, because its target assumes the best next action.
- Off-policy methods can reuse data that was collected by other policies. On-policy methods need fresh data.
- The maximum of noisy estimates is too high on average. Using separate estimates to choose and to evaluate removes most of that error.

A table needs an entry for every state and action. The next chapter replaces the table with a neural network, and several things that were safe here stop being safe.
