---
title: "Policy Gradients"
description: "Improving a policy directly by gradient ascent: the log-derivative trick, REINFORCE, reward to go and baselines."
sidebar:
  order: 7
  label: "Policy Gradients"
lastUpdated: 2026-12-31
---

Value methods take a detour. They learn how good everything is and then read off what to do. Sometimes the behavior is much simpler than the values behind it. Balancing a broom on your hand comes down to moving toward the side it's falling, and you can do that without predicting how many seconds it will stay up.

Policy gradient methods skip the detour. The policy is a network whose weights are adjusted so that good behavior becomes more likely. That works with continuous actions and with random policies, and it optimizes the thing we care about. The price is a noisy gradient, and most of this chapter is about making it less noisy.

## The objective

To improve a policy by gradient ascent we need a single number to climb. Let $\pi_\theta(a \mid s)$ be a policy with weights $\theta$. For a few discrete actions it can be a [softmax](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax) over scores. For continuous actions the network often gives the mean of a bell curve. The objective is the average return of the episodes it produces.

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

Here $\tau$ is a whole trajectory, unrelated to the blending rate $\tau$ in chapter 6, and $R(\tau)$ is its total reward. We'd like to compute $\nabla_\theta J$ and take steps in that direction.

There is a problem right away. The weights affect $J$ only through which trajectories get sampled. The reward itself doesn't contain $\theta$, and we can't differentiate through the environment, because we don't know its formula.

## The log-derivative trick

What we need is a way to write the gradient of an average as the average of something we can sample. Write $p_\theta(\tau)$ for the probability of a trajectory under the policy. The average is a sum over all possible trajectories, each weighted by its probability, and only those probabilities depend on $\theta$.

$$
\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau p_\theta(\tau)\, R(\tau) = \sum_\tau \nabla_\theta p_\theta(\tau)\, R(\tau)
$$

This is no longer an average, because the probabilities have been replaced by their gradients. A small identity repairs it. The derivative of $\log p$ is $\nabla p / p$, so $\nabla p = p\, \nabla \log p$. Substituting that puts the probability back in front.

$$
\sum_\tau \nabla_\theta p_\theta(\tau)\, R(\tau) = \sum_\tau p_\theta(\tau)\, \nabla_\theta \log p_\theta(\tau)\, R(\tau)
$$

Each term is weighted by $p_\theta(\tau)$ again, so the sum is an average over trajectories from the policy, and we can estimate it by sampling.

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\big[\nabla_\theta \log p_\theta(\tau)\, R(\tau)\big]
$$

The [probability of a trajectory](/tutorials/rl-fundamentals/markov-decision-processes/#policies) multiplies the policy's choices by the environment's transitions. The log turns that product into a sum, and the transition terms don't depend on $\theta$, so their gradient is zero.

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\Big]
$$

The unknown environment has dropped out. Everything left is something we can compute from sampled episodes.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/policy-gradients/#the-log-derivative-trick" data-from="It pushes up the probability" data-to="in proportion to how well the episode went.">What does the policy gradient do to the actions in an episode?</p>
</aside>

The formula has a simple reading. The term $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ is the direction that makes action $a_t$ more likely. It pushes up the probability of every action the agent took, in proportion to how well the episode went. When the return is negative, the push is downward. Supervised learning uses the same direction to make the correct label more likely. Here the label is whatever the agent did, and the return decides how much it counts.

## REINFORCE

Turning the formula into an algorithm takes three steps, repeated. Run the policy for some episodes, compute the gradient estimate from them, and update the weights. This is [REINFORCE](https://doi.org/10.1007/BF00992696), published by Ronald Williams in 1992.

Once the weights change, the old episodes no longer come from the current policy, and the formula requires that they do. REINFORCE throws them away and collects new ones. It is an on-policy method and needs a lot of experience.

The estimate is right on average. Any single batch can be far off, though. The return of an episode mixes the effects of hundreds of actions and a good deal of luck, and every action in it gets the same credit.

## Reward to go

One easy improvement removes noise without changing the average. An action can't affect rewards that came before it. Those rewards contribute nothing to the gradient on average, and in any one sample they add noise. We can drop them and weight each action by the rewards that followed.

$$
\nabla_\theta J(\theta) = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t\Big]
$$

Here $G_t$ is the plain sum of the rewards from step $t$ on, often called the **reward to go**.

In practice $G_t$ is usually [discounted](/tutorials/rl-fundamentals/markov-decision-processes/#returns-and-discounting), which cuts the noise further because distant rewards count for less. The result is no longer the exact gradient of $J$. If we discounted the objective itself, its gradient would carry an extra factor of $\gamma^t$ on each term, and the late steps of an episode would hardly be trained. Nearly everyone leaves that factor out.

## Baselines

The size of the reward matters in an unhelpful way. If every return is positive, every action that gets sampled is pushed up, good or bad. The better ones get pushed harder, and it all works out on average, but only after many samples have cancelled each other out.

Subtracting a **baseline** $b(s)$ fixes this. Actions that did better than the baseline are made more likely, and the others less likely.

$$
\nabla_\theta J(\theta) = \mathbb{E}\Big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\big(G_t - b(s_t)\big)\Big]
$$

The baseline can be any function of the state, as long as it doesn't depend on the action. A good choice is an estimate of the average return from that state, $V^\pi(s)$. Then $G_t - V(s_t)$ is a sample of the [advantage](/tutorials/rl-fundamentals/markov-decision-processes/#value-functions).

<details class="cm-collapse" id="baseline-proof">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Why a baseline leaves the average unchanged</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

For a fixed state, the extra term is

$$
\begin{aligned}
\mathbb{E}_{a \sim \pi_\theta}\big[\nabla_\theta \log \pi_\theta(a \mid s)\, b(s)\big] &= b(s) \sum_a \nabla_\theta \pi_\theta(a \mid s) \\
&= b(s)\, \nabla_\theta \sum_a \pi_\theta(a \mid s) = b(s)\, \nabla_\theta 1 = 0
\end{aligned}
$$

The first step uses $\pi \nabla \log \pi = \nabla \pi$. Probabilities always add up to one, so raising some lowers others by the same total, and a constant weight on all of them cancels. If $b$ depended on the action, it couldn't be pulled out of the sum and the argument would fail.

The same reasoning justifies reward to go. Rewards earned before step $t$ are fixed once we reach $s_t$, so they act like a baseline.

</details>

### Practice: One unlucky sample

Three options always pay 6, 5 and 4. The policy is a softmax that starts with equal probabilities of 1/3, the learning rate is 0.3, and the first sample happens to be the worst option.

<details class="cm-steps not-content" data-walkthrough="one-unlucky-sample">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One update with and without a baseline</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How a baseline keeps a bad action from being rewarded.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>For a softmax, sampling the third option gives the gradient direction (−1/3, −1/3, 2/3).</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>Without a baseline the weight is the reward of 4. The scores change by 0.3 × 4 times that direction, which is (−0.4, −0.4, 0.8).</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The worst option's probability jumps from 0.33 to 0.62.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>With a baseline of 5, the weight is 4 − 5 = −1. The scores change by (0.1, 0.1, −0.2).</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>The worst option's probability drops from 0.33 to 0.27.</div></li>
</ol>
</details>

Both versions have the same average gradient, $(1/3, 0, -1/3)$. Adding up the variance of the three components gives 16.9 without the baseline and 0.22 with it. With the baseline, each sample carries about 76 times less noise.

## REINFORCE on CartPole

We can see each improvement at work by training three versions on CartPole with six seeds each.

![Three versions of REINFORCE on CartPole](/images/rl-fundamentals/19g-reinforce-variants.png)

After 150,000 steps the version that uses the full return averages about 200 steps of balance. Reward to go reaches 413, and adding a learned baseline gets to 481 out of 500. The wide bands are typical for policy gradients. Two runs that differ only in their random seed can look like two different algorithms, and chapter 17 comes back to that.

Here is the full version in code. The loss is written so that its gradient is the policy gradient with a minus sign, since optimizers minimize.

One detail is easy to miss. CartPole stops every episode after 500 steps, even when the pole is still up. That isn't a failure, so the return shouldn't be counted as if nothing came after it. When the limit cuts an episode off, the code below starts from the value network's estimate of what was still to come. The runs in the figure used a simpler version that treats the cutoff as an ending.

```python
import gymnasium as gym
import numpy as np
import torch
from torch import nn

env = gym.make('CartPole-v1')
torch.manual_seed(0)
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
value = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 1))
policy_opt = torch.optim.Adam(policy.parameters(), lr=0.01)
value_opt = torch.optim.Adam(value.parameters(), lr=0.01)
gamma, history = 0.99, []

for iteration in range(30):
    states, actions, returns, lengths = [], [], [], []
    while sum(lengths) < 2000:
        state, _ = env.reset(seed=int(torch.randint(10**6, ())))
        rewards, done = [], False
        while not done:
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=policy(torch.as_tensor(state)))
            action = dist.sample()
            states.append(state)
            actions.append(action)
            state, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)
            done = terminated or truncated
        # The 500-step limit isn't a real ending, so estimate the rewards it cut off.
        with torch.no_grad():
            G = 0.0 if terminated else value(torch.as_tensor(state)).item()
        togo = []
        for r in reversed(rewards):
            G = r + gamma * G
            togo.append(G)
        returns += togo[::-1]
        lengths.append(len(rewards))

    s, a, G = torch.as_tensor(np.array(states)), torch.stack(actions), torch.tensor(returns)
    advantage = G - value(s)[:, 0].detach()
    advantage = advantage / G.std()          # keeps the step size similar as returns grow
    log_prob = torch.distributions.Categorical(logits=policy(s)).log_prob(a)
    policy_loss = -(log_prob * advantage).mean()
    policy_opt.zero_grad()
    policy_loss.backward()
    policy_opt.step()
    for _ in range(40):
        value_loss = ((value(s)[:, 0] - G) ** 2).mean()
        value_opt.zero_grad()
        value_loss.backward()
        value_opt.step()
    history.append(np.mean(lengths))

print(history[-1] > 3 * history[0])   # True
```

The printed loss of a policy gradient method isn't a measure of progress. It is a device for producing the right gradient, and it can go up while the policy improves. The number to watch is the average return.

## Strengths and limits

Policy gradients need nothing from the environment except samples. The reward can be a yes or no at the very end, and the actions can be joint torques or words. That flexibility is why they are used to train language models. The [agent tutorial](/tutorials/rl-for-llm-agents/policy-gradients/) works through the same update for a model that calls tools.

Their weakness is the amount of data. Each batch supports one careful step and is thrown away. They also follow a local slope. If random behavior never stumbles on a reward, every return is the same and there is nothing to climb.

## Key takeaways

- Policy gradient methods adjust a policy's weights directly to raise the average return.
- The log-derivative trick turns the gradient into an average over sampled episodes, and the unknown environment drops out.
- Each action becomes more or less likely in proportion to the weight placed on it.
- Reward to go ignores rewards that came before the action. A baseline subtracts what was expected anyway. Both cut noise and leave the average gradient alone.
- REINFORCE has to collect new episodes after every update.

The return still contains all the luck in the rest of the episode. Actor-critic methods replace most of it with a learned estimate.
