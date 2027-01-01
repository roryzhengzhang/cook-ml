---
title: "Proximal Policy Optimization"
description: "Taking several safe updates from one batch: importance sampling, trust regions, the clipped objective and the settings that matter."
sidebar:
  order: 10
  label: "PPO"
lastUpdated: 2026-12-31
---

A bad step in supervised learning is a nuisance. The data is still there, and the next steps repair the damage. In on-policy RL a bad step can end the run. The damaged policy collects the next batch, that batch contains nothing but failures, and there may be no good behavior left to learn from.

Small steps would be safe, but they'd waste experience that was expensive to collect. Proximal Policy Optimization, or [PPO](https://arxiv.org/abs/1707.06347), is a practical compromise. It takes many small updates on the same batch and removes the incentive to keep going once the policy has changed by a certain amount. It has been the default choice for a wide range of problems for years, from simulated robots to language models.

## Importance sampling

To reuse a batch, we need to correct for the fact that it was collected by a slightly different policy. Suppose the old policy chose an action 20% of the time and the new one would choose it 50% of the time. That action is underrepresented in our data by a factor of 2.5, so we count each occurrence 2.5 times.

**Importance sampling** is this correction. An average under one distribution can be computed from samples of another by weighting each sample with the ratio of its probabilities. For a policy the ratio is

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}
$$

and the objective we can optimize on old data is

$$
L(\theta) = \mathbb{E}_{\text{old}}\big[\rho_t(\theta)\, \hat{A}_t\big]
$$

At the moment of collection all the ratios are 1, and the gradient of this objective is exactly the [actor-critic gradient](/tutorials/rl-fundamentals/actor-critic/#the-critic).

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/ppo/#importance-sampling" data-from="The correction covers actions and leaves out states" data-to="would visit different states as well">Why does the importance-weighted objective become unreliable when the policies drift apart?</p>
</aside>

The correction covers actions and leaves out states. A policy that behaves differently would visit different states as well, and nothing in the ratio accounts for that. The advantages were also estimated for the old policy. So the objective can be trusted only while the new policy stays close to the old one. Push further, and the optimizer finds large ratios on a few lucky samples and runs off with them.

## Trust regions

"Stay close" needs a definition. Limiting how much the weights change doesn't do it, because a tiny change in some weights can flip the behavior while a big change in others does nothing. It makes more sense to measure the change in the action probabilities.

The usual measure is the **KL divergence**, which is zero when two distributions are the same and grows as they separate. [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477), or TRPO, maximizes the objective above under a limit on the average KL divergence between the old and new policies.

$$
\max_\theta\; \mathbb{E}\big[\rho_t(\theta)\, \hat{A}_t\big] \quad \text{subject to} \quad \mathbb{E}\big[\mathrm{KL}(\pi_{\text{old}} \,\|\, \pi_\theta)\big] \le d
$$

Here $d$ is the largest change we allow. This works well and has theory behind it. Solving the constrained problem takes second-order information about the policy, which makes the code complicated and awkward to combine with large networks.

<details class="cm-collapse" id="natural-gradient">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">The natural gradient</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

For small changes, the KL divergence is approximately $\tfrac{1}{2} \Delta\theta^\top F\, \Delta\theta$, where $F$ is the **Fisher information matrix**, the average of $\nabla \log \pi\, \nabla \log \pi^\top$. Maximizing a linear objective under that quadratic limit gives a step in the direction $F^{-1} g$, where $g$ is the ordinary policy gradient. This is the **natural gradient**.

Multiplying by $F^{-1}$ makes the step independent of how the policy happens to be parameterized. Directions that change the behavior a lot get small steps, and directions that barely matter get large ones. TRPO computes $F^{-1} g$ with the conjugate gradient method, which needs only products of $F$ with vectors, and then does a line search to make sure the KL limit holds.

</details>

## The clipped objective

PPO gets a similar effect with one line of code. It builds the limit into the objective by **clipping** the ratio.

$$
L(\theta) = \mathbb{E}\Big[\min\big(\rho_t \hat{A}_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, \hat{A}_t\big)\Big]
$$

The function $\mathrm{clip}$ forces its first argument into the given range, and $\epsilon$ is usually 0.1 to 0.2.

![The PPO objective for one action](/images/rl-fundamentals/19i-ppo-objective.png)

For an action that turned out well, raising its probability helps until the ratio reaches $1 + \epsilon$. Beyond that the objective is flat, so the gradient from this sample is zero and there's no reason to push further. For a bad action the same happens at $1 - \epsilon$. The minimum matters in the other direction. If the policy has moved the wrong way, making a bad action more likely, the objective is not clipped and the gradient can undo the mistake.

Nothing here forbids a large change. Weights are shared between states, so an update for one sample can move the ratio of another well past the limit. Clipping only stops rewarding it. Many implementations also measure the KL divergence as they go and stop early when it gets too large.

### Practice: The clipped objective on two actions

The flat parts are easiest to see with numbers. Here ε is 0.2.

<details class="cm-steps not-content" data-walkthrough="the-clipped-objective-on-two-actions">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Clipping a good and a bad action</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How clipping limits the gain from changing one action.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The first action has an advantage of 2, and its probability went from 0.4 to 0.6, so the ratio is 1.5.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The unclipped value is 1.5 × 2 = 3, and the clipped value is 1.2 × 2 = 2.4. The minimum is 2.4, and raising the probability further gains nothing.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The second action has an advantage of −1, and its probability rose from 0.5 to 0.7, so the ratio is 1.4.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The unclipped value is −1.4, and the clipped value is −1.2. The minimum is −1.4, which is unclipped, so the gradient still pushes this action back down.</div></li>
</ol>
</details>

## The PPO loop

The rest of PPO is the [actor-critic loop](/tutorials/rl-fundamentals/actor-critic/#the-actor-critic-loop) with one change. Instead of a single update per batch, it makes several passes over the data in shuffled minibatches.

1. Collect a batch with the current policy, and store the probability of each action taken.
2. Compute advantages with GAE.
3. For a few epochs, shuffle the batch and update on minibatches with the clipped loss, the critic's loss and an optional entropy bonus.
4. Throw the batch away and repeat.

The loss for one minibatch fits in a short function.

```python
import torch

def ppo_loss(new_log_prob, old_log_prob, advantage, new_value, returns, entropy, eps=0.2):
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    ratio = torch.exp(new_log_prob - old_log_prob)
    unclipped = ratio * advantage
    clipped = ratio.clamp(1 - eps, 1 + eps) * advantage
    policy_loss = -torch.min(unclipped, clipped).mean()
    value_loss = 0.5 * ((new_value - returns) ** 2).mean()
    return policy_loss + value_loss - 0.01 * entropy.mean()
```

The old log probabilities must come from the moment the actions were sampled. Recomputing them with the updated network makes every ratio 1 and quietly turns the clipping off.

## PPO on CartPole

We compared PPO, the same code with the clipping removed, and REINFORCE with a baseline. Each ran with six seeds, and both PPO versions made ten passes over each batch of 2,048 steps.

![PPO and REINFORCE on CartPole](/images/rl-fundamentals/19i-ppo-and-reinforce.png)

After 40,000 steps PPO averaged 442 and REINFORCE 254. By 100,000 steps all six PPO runs held the perfect score of 500. PPO reuses each batch and estimates advantages with GAE, but our two programs also differ in network size and learning rate, so this test can't say how much each of those matters. The fairer comparison is the one with the clipping removed, where nothing else changes.

Without clipping, the first few updates were the fastest of all. Then the runs began to collapse and recover at random, and after 100,000 steps they averaged 237. That's the failure from the start of the chapter.

## Settings that matter

PPO has a reputation for working out of the box, but it still has settings that can sink it. These are reasonable places to begin.

| Setting | Common values | What goes wrong |
| --- | --- | --- |
| Clip range | 0.1 to 0.2 | Larger values allow collapses |
| Epochs per batch | 3 to 10 | Too many drive the policy away from its data |
| Steps per batch | 2,000 to 100,000 or more | Small batches give noisy advantages |
| Discount | 0.99 to 0.999 | Too low makes the agent short-sighted |
| GAE $\lambda$ | 0.9 to 0.97 | Low values lean on a poor critic |

Useful signs of trouble are a KL divergence that jumps, a large share of clipped samples, and an entropy that drops to zero early.

PPO is still on-policy. It suits problems where experience is cheap, such as fast simulators that run thousands of copies in parallel. Throwing away every batch is hard to justify when practice is scarce, such as on a real robot that gets a few hours of it.

## Key takeaways

- In on-policy RL a bad update also ruins the next batch of data, so the size of each step matters.
- Importance weights let a batch be reused, as long as the policy stays close to the one that collected it.
- TRPO enforces closeness with a limit on the KL divergence. PPO approximates that by clipping the probability ratio.
- Clipping stops rewarding large changes, but the policy can still drift too far, so it's worth watching the KL divergence.
- PPO is a strong default when experience is cheap.

A real robot may not be able to supply that much experience. There, each step is precious and old data has to be kept and reused.
