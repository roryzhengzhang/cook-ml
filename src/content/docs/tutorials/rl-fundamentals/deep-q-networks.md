---
title: "Deep Q-Networks"
description: "Q-learning with neural networks: function approximation, why it can diverge, replay buffers, target networks and the common improvements to DQN."
sidebar:
  order: 7
  label: "DQN"
lastUpdated: 2026-12-31
---

With a table, whatever the agent learns about one position says nothing about a nearly identical one. When the input is a camera image, for example, the agent will almost never see exactly the same state twice. To be useful at that scale, learning has to carry over from states the agent has seen to states it hasn't.

Neural networks are good at that, and the obvious plan is to train one on the Q-learning targets. Done naively, it tends to fail in dramatic ways. This chapter covers why that happens and the two additions that made it work well enough to play Atari games from pixels. The result is the **deep Q-network**, or DQN. The [first version](https://arxiv.org/abs/1312.5602) in 2013 had the replay buffer, and the [2015 version](https://doi.org/10.1038/nature14236) added the target network.

## Function approximation

Replacing the table means computing $Q(s, a)$ from a set of weights $\theta$ that is far smaller than the number of states. We write $Q_\theta(s, a)$. For a game with a few possible moves, the network takes the state as input and gives one output per action, so a single pass gives every value needed for the maximum.

Training looks like regression. For each transition we form the Q-learning target and reduce the squared gap.

$$
L(\theta) = \big(y - Q_\theta(s, a)\big)^2 \qquad y = r + \gamma \max_{a'} Q_\theta(s', a')
$$

When $s'$ ends the episode, the target is just $r$.

Two things separate this from the regression in a supervised course. Changing $\theta$ to fix one state moves the values of many others, which is the generalization we wanted and also a source of trouble. And the label $y$ is computed from the same network we're training, so each time the network changes, the labels change too.

In practice the gradient treats $y$ as a constant. We move the prediction toward the target and never the target toward the prediction. This is called a **semi-gradient** method, and it means the algorithm isn't truly descending any fixed loss.

## The deadly triad

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/deep-q-networks/#the-deadly-triad" data-from="Any two of these" data-to="all three together can diverge.">Which three ingredients can make value estimates blow up when combined?</p>
</aside>

With a table, Q-learning is known to converge under mild conditions. With a network, the values can grow without limit even when every reward is zero. Sutton and Barto name three ingredients behind this and call them the **deadly triad**. They are function approximation, bootstrapping and off-policy data. Any two of these can usually be managed, but all three together can diverge.

Divergence here means that raising one estimate raises its own target by more, which raises the estimate again.

### Practice: A value that feeds itself

One weight is enough to see it. Suppose a linear model gives one state the value w and the next state the value 2w. All rewards are zero and the episode ends after the second state, so the true values are zero. The discount is 0.9, the step size is 0.1, and we only ever train on this one transition.

<details class="cm-steps not-content" data-walkthrough="a-value-that-feeds-itself">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Divergence with one weight</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How a shared weight can push its own target away.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>With w = 1, the prediction is 1 and the target is 0 + 0.9 × 2 = 1.8.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The error is 0.8, so the weight becomes 1 + 0.1 × 0.8 = 1.08.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The prediction is now 1.08, and the target has moved to 0.9 × 2.16 ≈ 1.94. The gap has grown from 0.8 to 0.86.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Every update multiplies the weight by 1.08, so after 100 updates it is over 2,000.</div></li>
</ol>
</details>

On-policy data would rescue this example. The agent would also train on the step out of the second state, where the target is 0, and that would pull the shared weight down.

## Replay buffers

Consecutive steps of an episode look alike. A network trained on them in order sees a hundred near-copies of the same situation, adapts to it, and forgets what it knew about the others. Ordinary stochastic gradient descent assumes that the examples in a batch are roughly independent.

A **replay buffer** stores the most recent transitions, often up to a million of them. Each training step draws a random batch from the whole buffer, which mixes together different episodes and different stages of learning. Every transition is also used many times, so the agent gets more learning out of each step in the environment.

This is only allowed because Q-learning is [off-policy](/tutorials/rl-fundamentals/q-learning/#on-policy-and-off-policy-learning). Old transitions were collected by earlier, worse versions of the policy. They still describe truthfully what the environment does, and the target needs nothing more.

## Target networks

Chasing a target that moves with every update is what keeps the feedback loop going. A **target network** is a copy of the network whose weights $\bar\theta$ are held still and refreshed only now and then.

$$
y = r + \gamma \max_{a'} Q_{\bar\theta}(s', a')
$$

Between refreshes the problem really is regression with fixed labels. Some implementations copy the weights every few hundred or few thousand steps. Others blend them in a little at a time, with $\bar\theta \leftarrow (1-\tau)\bar\theta + \tau\theta$ and a small $\tau$ such as 0.005.

A target network slows the feedback loop without removing its cause. In the one-weight example above, the values would still grow, one refresh at a time. In practice, slowing things down is often enough for the rewards and the rest of the data to keep the values in line.

## What each part contributes

We trained a small DQN on **CartPole**, where the agent balances a pole on a moving cart and gets 1 point per step, up to 500. Then we removed one part at a time, with five random seeds for each version.

![DQN with and without its stabilizers](/images/rl-fundamentals/19f-dqn-parts.png)

On the left, lines show the average over the seeds and the shading runs from the worst seed to the best. On the right, each line is the median seed.

With a discount of 0.99, no state can be worth more than 100, which is the dotted line on the right. Without the target network, the predicted values passed 300 million. The agent's scores collapsed to about 10 points, the same as always pushing in one direction.

The replay buffer made much less difference here. Training on the latest 64 transitions ended at an average of 327 points, against 365 for the full version, and the seeds overlap too much to call that a real gap. CartPole is tiny, and recent experience covers most of what matters. The buffer earns its place on longer and more varied tasks. Even the full version hasn't solved CartPole reliably after 40,000 steps, and its score wanders on the way up.

Here is a complete DQN. It needs PyTorch and Gymnasium.

```python
import copy
import gymnasium as gym
import numpy as np
import torch
from torch import nn

def train_dqn(steps=5000, gamma=0.99, batch=64, seed=0):
    env = gym.make('CartPole-v1')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    q = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    target = copy.deepcopy(q)
    optimizer = torch.optim.Adam(q.parameters(), lr=5e-4)
    buffer, scores, score = [], [], 0
    state, _ = env.reset(seed=seed)

    for t in range(steps):
        epsilon = max(0.05, 1 - t / 4000)
        if rng.random() < epsilon:
            action = int(rng.integers(2))
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(state)).argmax())
        next_state, reward, terminated, truncated, _ = env.step(action)
        buffer.append((state, action, reward, next_state, terminated))
        state, score = next_state, score + reward
        if terminated or truncated:
            scores.append(score)
            score = 0
            state, _ = env.reset()

        if len(buffer) >= 1000:
            picks = [buffer[i] for i in rng.integers(len(buffer), size=batch)]
            s, a, r, s2, done = (torch.as_tensor(np.array(column)) for column in zip(*picks))
            with torch.no_grad():
                best_next = target(s2).max(dim=1).values
                y = r.float() + gamma * (1 - done.float()) * best_next
            prediction = q(s).gather(1, a[:, None])[:, 0]
            loss = nn.functional.smooth_l1_loss(prediction, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if t % 200 == 0:
            target.load_state_dict(q.state_dict())
    return scores

scores = train_dqn()
print(np.mean(scores[:10]) < np.mean(scores[-10:]))   # True
```

The loss here is smooth L1. It is squared error for small gaps and grows linearly for large ones, so one bad target can't cause a huge update.

The code stores `terminated` and ignores `truncated` in the target. An episode that was cut off by a time limit didn't really end, so its last state still has a future worth counting.

## Improvements to DQN

Several additions are common enough that "DQN" today usually includes some of them.

- **Double DQN** lets the current network choose the next action and the target network score it. This is [double Q-learning](/tutorials/rl-fundamentals/q-learning/#maximization-bias) using a second network that is already there, and it [reduces overestimation](https://arxiv.org/abs/1509.06461) for almost no extra cost.
- **N-step targets** use a few real rewards before bootstrapping, for the reasons given in the section on [n-step returns](/tutorials/rl-fundamentals/learning-from-experience/#n-step-returns). With old data the extra rewards came from an older policy. Most implementations ignore the mismatch, and the results are usually fine.
- [Prioritized replay](https://arxiv.org/abs/1511.05952) samples surprising transitions more often.
- **Dueling networks** split the last layers into a state value and an advantage per action, which helps when many actions are about equally good.

The [Rainbow](https://arxiv.org/abs/1710.02298) paper combined six improvements and tested what each one added. N-step targets and prioritized replay mattered most in that study.

<details class="cm-collapse" id="distributional-rl">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Distributional RL</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

An average hides a lot. For example, an action that always returns 5 and one that returns 0 or 10 with equal chance have the same Q-value. [Distributional RL](https://arxiv.org/abs/1707.06887) predicts the whole distribution of returns. One version gives the network a probability for each of 51 fixed return levels and trains it with cross entropy against a shifted and discounted copy of the next state's distribution.

The agent still acts on the mean, so it isn't obvious why this helps. A common explanation is that predicting a distribution gives the network a richer training signal and better behaved gradients than predicting one number.

</details>

## Key takeaways

- A network lets learning carry over between similar states, and it ties their values together in ways that can backfire.
- Function approximation, bootstrapping and off-policy data can combine to make values diverge.
- A replay buffer breaks up correlated data and reuses each transition many times.
- A target network holds the labels still for a while. In our CartPole test the values exploded without one.
- N-step targets and prioritized replay helped most in the Rainbow study. Double DQN is a nearly free guard against overestimation.

DQN has to find the maximum over actions at every step, which assumes there are only a few of them. Policy gradients take another route and adjust the policy itself.
