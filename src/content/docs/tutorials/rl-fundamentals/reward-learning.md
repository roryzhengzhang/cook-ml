---
title: "Reward Learning"
description: "Getting a reward signal from people: reward misspecification, goal classifiers, inverse RL, preference models, overoptimization and DPO."
sidebar:
  order: 15
  label: "Reward Learning"
lastUpdated: 2026-12-31
---

An agent optimizes the reward it's given, and the reward we give is rarely quite what we meant. Even when everyone agrees on the goal, such as a clean kitchen, nobody can write the formula. The same goes for a helpful answer or a polite driver.

People are much better at recognizing good behavior than at defining it. Reward learning makes use of that. It builds a reward function from examples, demonstrations or comparisons, and hands the result to the algorithms from earlier chapters. It also creates a new way to fail, because the agent is now optimizing somebody's guess at what we want.

## Misspecified rewards

Rewards written by hand often fall into one of two traps. A **sparse** reward, paid only on success, is easy to get right and gives the agent nothing to learn from until it succeeds by accident. A **shaped** reward adds hints along the way, such as credit for getting closer to the goal. Hints speed up learning and can be collected without ever finishing the task.

For example, a boat racing agent trained by OpenAI earned points for hitting targets along the course. It found a small lagoon where the targets kept reappearing, and it drove in circles there, on fire, collecting points and never finishing the race. Behavior like this is called **reward hacking**. The agent did exactly what it was paid for.

<details class="cm-collapse" id="potential-shaping">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Shaping that can't be exploited</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

One form of shaping is provably safe. Choose any function $\Phi(s)$ that scores states, such as the negative distance to the goal, and add

$$
\gamma\, \Phi(s') - \Phi(s)
$$

to each reward. Over an episode these terms telescope, and what's left depends only on the starting state as long as $\Phi$ is zero at the end. Every policy's return shifts by the same amount, so the best policy stays the best. Driving in circles gains nothing over the whole episode, because the terms cancel apart from the start.

</details>

## Goal classifiers

Showing the agent what success looks like can be easier than describing it. We collect examples of finished states, such as photos of a set table, and train a classifier to tell them from other states. Its output becomes the reward.

A fixed classifier doesn't last long against an optimizer. It has only seen normal images, and the agent will find some odd arrangement that scores as a set table and isn't one. The usual fix is to keep adding the states the agent visits to the negative examples and keep training. The classifier then learns to reject each trick as it appears.

This has a side effect. Once the agent really does set the table, its successes go into the negative examples too, and the classifier is taught to doubt them. If the visited states are allowed to pile up, the reward for a true success sinks toward zero. Training on equal numbers of positive and negative examples prevents the worst of it. A perfect classifier then gives a success at least 50%, while failures stay near zero.

Generative adversarial networks work the same way, with one network making fake images and another trying to spot them. [GAIL](https://arxiv.org/abs/1606.03476) applies the idea to demonstrations. A classifier tries to tell the agent's behavior from the expert's, and the agent is rewarded for fooling it.

## Inverse RL

Demonstrations contain hints about goals as well as actions. For example, if a driver takes a longer route past the school at three in the afternoon, they probably care about something other than time. **Inverse RL** looks for a reward function that would explain the behavior.

The problem has no unique answer, since a reward of zero everywhere makes any behavior optimal. Maximum entropy inverse RL narrows this down by assuming that people choose better options more often without being perfect. When the environment itself isn't random, that makes trajectories exponentially more likely the higher their reward.

$$
p(\tau) \propto \exp\big(R_\psi(\tau)\big)
$$

Here $R_\psi$ is the reward network. Training raises its output on the demonstrated trajectories and lowers it on those that the current policy produces, until the two look equally good. That means solving an RL problem again and again inside the training loop, which makes the method expensive.

The reason to go to this trouble is transfer. For example, a copied action is useless on a different road. A recovered goal has a chance of telling the agent what to do there, as long as the reward captured the goal and not a habit of that one road.

## Learning from preferences

People compare more reliably than they score. For example, asking someone to rate a robot's motion from 1 to 10 gives inconsistent numbers. Asking which of two motions is better gives much cleaner answers, and the person doesn't need to be able to do the task. [Learning from preferences](https://arxiv.org/abs/1706.03741) trains a reward model on such comparisons.

The link between rewards and choices is the **Bradley-Terry model**. The chance that someone prefers $A$ to $B$ depends on the difference between their rewards, passed through a sigmoid.

$$
P(A \succ B) = \frac{1}{1 + e^{-(R(A) - R(B))}}
$$

For example, with equal rewards the choice is a coin flip. A difference of 1 gives 73%, and a difference of 2 gives 88%. Training minimizes the [cross entropy](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#cross-entropy-loss) between this prediction and the recorded choices, $-\log P(\text{preferred} \succ \text{rejected})$.

### Practice: Loss on one comparison

A reward model scores two answers, and a person preferred the first. The loss shows how much the model has to change.

<details class="cm-steps not-content" data-walkthrough="loss-on-one-comparison">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Three cases of one comparison</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the preference loss reacts to right and wrong rankings.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>If the model gives both answers the same reward, it predicts 50%. The loss is −ln(0.5) ≈ 0.69.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>If it scores the preferred answer higher by 1, it predicts 73%, and the loss falls to 0.31.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>A model that gets the order wrong by 1 gives the person's choice only 27%, and the loss rises to 1.31.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Adding 5 to both scores changes nothing. Only differences matter, so the zero point of a learned reward is arbitrary.</div></li>
</ol>
</details>

The loss itself is one line, and under a thousand comparisons are enough to recover a simple preference.

```python
import numpy as np
import torch

rng = np.random.default_rng(0)
torch.manual_seed(0)
true_weights = np.array([2.0, -1.0, 0.0])
A, B = rng.normal(size=(2, 800, 3))
p = 1 / (1 + np.exp(-((A - B) * true_weights).sum(axis=1)))
a_wins = rng.random(800) < p
preferred = torch.tensor(np.where(a_wins[:, None], A, B), dtype=torch.float32)
rejected = torch.tensor(np.where(a_wins[:, None], B, A), dtype=torch.float32)

reward = torch.nn.Linear(3, 1)
optimizer = torch.optim.Adam(reward.parameters(), lr=0.05)
for _ in range(500):
    loss = -torch.nn.functional.logsigmoid(reward(preferred) - reward(rejected)).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

learned = reward.weight.detach().numpy()[0]
print(np.abs(learned - true_weights).max() < 0.4)   # True
```

## Overoptimization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/reward-learning/#overoptimization" data-from="A learned reward is accurate" data-to="and true quality separate.">Why can a policy get worse while its reward model score keeps rising?</p>
</aside>

A learned reward is accurate on behavior like the examples it was trained on. Optimization moves away from those examples. At first the score and true quality rise together. After a while the optimizer starts to select for the reward model's errors, and the score and true quality separate.

This can be measured when the true reward is known. We made up 20 small worlds in which more of one feature is good up to a point and bad beyond it. The reward model was a simple weighted sum, so the best it could learn from its 1,000 comparisons was "more is better". That is a good summary of ordinary examples and a bad one of extreme examples.

![Reward model score and true reward](/images/rl-fundamentals/19n-reward-overoptimization.png)

Picking the top scorer out of more candidates is a simple way to optimize harder. Up to about 128 candidates, true reward improves. At 4,096 the reward model is more pleased than ever, and a third of the real gain has been lost. More data doesn't fix it, and the same thing happened with 20,000 comparisons. A small neural network trained on the original 1,000 kept improving over this range, because it could represent the peak. Real reward models have blind spots too, and they are harder to find.

[Experiments with language models](https://arxiv.org/abs/2210.10760) show the same rise and fall. Asking people to judge every answer would have been too expensive, so a larger reward model played the part of the true reward.

The standard protection is to limit how far the policy can move from a trusted starting point. Training maximizes the learned reward minus a penalty on the KL divergence from a reference policy. Collecting new comparisons on the policy's current behavior helps as well, since it repairs the reward model where the policy has gone.

## Preferences for language models

The best-known use of these ideas is turning a pretrained language model into an assistant. People compare pairs of answers, a reward model learns from the comparisons, and [PPO](/tutorials/rl-fundamentals/ppo/) tunes the model with a KL penalty toward its starting point. This is called RLHF, for reinforcement learning from human feedback. The [post-training chapter](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/) of LLM Fundamentals goes through it in detail.

**Direct preference optimization**, or [DPO](https://arxiv.org/abs/2305.18290), gets rid of both the reward model and the RL loop. Let $\beta$ be the strength of the KL penalty. The best policy under that objective takes the reference policy and multiplies each answer's probability by $\exp(R(x, y)/\beta)$, then rescales so the probabilities add up to 1. If we treat the policy we're training, $\pi_\theta$, as that best policy and solve for the reward, we get

$$
R(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \text{a term that depends only on } x
$$

for a prompt $x$ and an answer $y$. The extra term cancels when two answers to the same prompt are compared. Putting this into the Bradley-Terry loss gives an ordinary supervised loss on the policy itself. It's simple and stable. It also learns only from a fixed set of comparisons, so it shares some of the limits of [offline RL](/tutorials/rl-fundamentals/offline-rl/).

For math and code there's often no need to learn a reward, because a program can check the answer. Training on verified outcomes, as [DeepSeek-R1-Zero](https://arxiv.org/abs/2501.12948) did, avoids a reward model's blind spots, though a weak checker can be fooled too. The [tutorial on tool-using agents](/tutorials/rl-for-llm-agents/) builds a system of that kind.

## Human feedback in practice

Comparisons record what people chose, and that isn't always what's good for them. Raters get tired, disagree with each other, and prefer answers that are long or sound confident. A reward model learns those habits along with everything else. Averaging over people who want different things can also produce a reward that suits nobody. A [survey of open problems](https://arxiv.org/abs/2307.15217) goes through many of these issues.

Some habits help. Keep a set of comparisons the reward model never trains on. Look at the top-scoring outputs by hand, since that is where hacks show up first. The final policy needs fresh human evaluation too, since it was trained to please the reward model.

## Key takeaways

- Agents optimize the reward as written. Hand-written hints can often be collected without doing the task.
- Classifiers, demonstrations and comparisons can all be turned into rewards.
- The Bradley-Terry model turns differences in reward into choice probabilities, and only differences matter.
- Optimizing a learned reward too hard can make true performance fall. Staying near a reference policy limits this.
- DPO trains directly on preferences without a separate reward model or RL loop.

Even a perfect reward is no help to an agent that never finds it. The last part of the tutorial begins with that problem.
