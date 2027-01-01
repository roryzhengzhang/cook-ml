---
title: "Actor-Critic Methods"
description: "Combining a policy with a learned value function: critics, advantage estimates, generalized advantage estimation and the actor-critic loop."
sidebar:
  order: 9
  label: "Actor-Critic"
lastUpdated: 2026-12-31
---

Waiting for a whole episode to play out is an expensive way to judge one action. So much happens afterward that the action's own effect is hard to see. It's often possible to judge sooner. For example, a coach comments on a pass without waiting for the end of the season. Coaches know roughly how promising each position is, and they can tell at once whether the pass made things better.

Actor-critic methods give the policy that kind of coach. One network acts, and a second learns to judge. The judge is a value function trained as in [Learning From Experience](/tutorials/rl-fundamentals/learning-from-experience/). It makes the policy gradient much less noisy, but it brings its own mistakes along.

## The critic

The [baseline](/tutorials/rl-fundamentals/policy-gradients/#baselines) in REINFORCE was already a learned value function, used only to subtract what was expected. It can do more. If $V_\phi(s)$ estimates the value of any state, then after one step we can judge the action by comparing where we ended up with where we started.

$$
\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
$$

This is the [TD error](/tutorials/rl-fundamentals/learning-from-experience/#temporal-difference-learning). If the critic were exact, its average for a given state and action would be the advantage of that action. The policy is the **actor** and the value network, with its own weights $\phi$, is the **critic**. The actor's gradient is

$$
\nabla_\theta J(\theta) \approx \mathbb{E}\big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, \hat{A}_t\big]
$$

where $\hat{A}_t$ is any estimate of the advantage. The TD error is one choice, and $G_t - V_\phi(s_t)$ is another.

The critic is trained by regression. Its targets can be full returns or bootstrapped ones, with the same trade between noise and bias as before.

## Advantage estimates

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/actor-critic/#advantage-estimates" data-from="A critic that is wrong" data-to="Only a better critic will.">What goes wrong if the policy gradient relies entirely on the critic?</p>
</aside>

How far to trust the critic is the main design decision. Using the TD error alone gives a low-noise signal. A critic that is wrong about the next state then sends the actor in the wrong direction, and averaging over more episodes won't remove that error. Only a better critic will. The full return avoids that problem, but it is very noisy.

[N-step returns](/tutorials/rl-fundamentals/learning-from-experience/#n-step-returns) interpolate between the two. We collect $n$ real rewards, add the critic's value of the state we reached, and subtract the value of the state we started from. The longer the horizon, the less the critic matters.

## Generalized advantage estimation

Picking a single $n$ means throwing away what the other lengths would have said. [Generalized advantage estimation](https://arxiv.org/abs/1506.02438), or GAE, averages all of them with weights that shrink for longer ones. The average simplifies to a discounted sum of TD errors.

$$
\hat{A}_t = \delta_t + (\gamma\lambda)\,\delta_{t+1} + (\gamma\lambda)^2\,\delta_{t+2} + \cdots
$$

The number $\lambda$ sets the balance. At $\lambda = 0$ only the first TD error remains. At $\lambda = 1$ the critic's intermediate values cancel out, because each one is added by one TD error and subtracted by the next. What's left is $G_t - V_\phi(s_t)$. As with returns, each estimate can be computed from the one after it.

$$
\hat{A}_t = \delta_t + \gamma\lambda\, \hat{A}_{t+1}
$$

### Practice: Three steps of GAE

An episode has three steps with rewards 0, 0 and 1. The critic values the three states at 0.5, 0.6 and 0.8. The discount is 0.9 and λ is 0.5.

<details class="cm-steps not-content" data-walkthrough="three-steps-of-gae">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Advantages computed backward</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How TD errors add up to an advantage estimate.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The TD errors are 0 + 0.9 × 0.6 − 0.5 = 0.04, then 0 + 0.9 × 0.8 − 0.6 = 0.12, then 1 + 0 − 0.8 = 0.2. Nothing follows the last step, so its next value is 0.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The last advantage is just its TD error, 0.2.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The middle one is 0.12 + 0.45 × 0.2 = 0.21, where 0.45 is 0.9 × 0.5.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The first one is 0.04 + 0.45 × 0.21 ≈ 0.135.</div></li>
</ol>
</details>

With $\lambda = 1$ the first advantage would be 0.31, which is the discounted reward of 0.81 minus the 0.5 the critic expected.

To measure the trade-off, we returned to the [random walk](/tutorials/rl-fundamentals/learning-from-experience/#n-step-returns) of 19 states, this time paying 1 at the right end and 0 at the left, with no discount. We estimated the advantage of stepping right from the middle state, with every later step random as before. We gave it 60 different critics, each wrong by random amounts of about 0.1 per state. We left out the critic's error at the starting state itself. It shifts the advantage of every action there by the same amount, so like any [baseline](/tutorials/rl-fundamentals/policy-gradients/#baselines) it doesn't bias the policy gradient.

![Two sources of error in an advantage estimate](/images/rl-fundamentals/19h-gae-bias-and-variance.png)

The middle state is worth 0.5 and the one to its right 0.55, so the true advantage is 0.05. At $\lambda = 0$ the critic's mistakes cause a typical error of 0.10, twice the size of the signal, and it's the same error in every episode. At $\lambda = 1$ the remaining error is just sampling noise, and the spread between episodes is 0.50. Averaging over a large batch shrinks the spread but does nothing for the critic's error. That's why values of $\lambda$ around 0.95 are popular in methods that train on thousands of steps at a time.

```python
import numpy as np

def gae(rewards, values, last_value, gamma, lam):
    """values[t] is the critic's estimate for step t. last_value is 0 if the episode ended."""
    values = np.append(values, last_value)
    advantages, running = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
    return advantages

print(gae([0, 0, 1], [0.5, 0.6, 0.8], 0, 0.9, 0.5).round(4))   # [0.1345 0.21   0.2   ]
```

## The actor-critic loop

Putting the pieces together gives a loop that most policy gradient implementations share.

1. Run the policy for a fixed number of steps, often in many copies of the environment at once.
2. Compute the critic's values, then the advantages.
3. Update the actor using those advantages as fixed weights.
4. Update the critic toward $\hat{A}_t + V_\phi(s_t)$, which is an estimate of the return.
5. Discard the data and start again.

Because of bootstrapping, step 1 doesn't have to wait for episodes to finish. If a batch stops in the middle of one, the critic's value of the last state stands in for the rest.

The parallel copies do more than save time. They put many different situations into each batch, which breaks up correlated data much as a replay buffer does for DQN. The well-known version of this loop is called **advantage actor-critic**, or A2C.

## Details that matter

Small choices have a large effect in practice, and a few are nearly universal.

- **Advantages are treated as constants** in the actor's loss. Letting gradients flow from the actor's loss into the critic trains the critic to do the wrong thing.
- **Normalizing advantages** within a batch, by subtracting their mean and dividing by their standard deviation, keeps the step size steady when the scale of the rewards changes.
- **An entropy bonus** adds a small reward for keeping the policy random. Entropy measures how spread out the action probabilities are. Without the bonus, a policy can become certain of a mediocre action early and stop exploring.
- **Episode endings need care.** The next value is 0 when the episode truly ended and the critic's estimate when it was cut off by a time limit.

Sharing layers between actor and critic can save computation when the input is an image. Their losses then pull on the same weights and have to be balanced. For small inputs two separate networks are simpler and usually work better.

## Key takeaways

- The actor is the policy, and the critic is a learned value function that judges its actions.
- The TD error is a one-step estimate of the advantage. It has little noise, but it inherits the critic's mistakes.
- GAE blends short and long estimates using $\lambda$. Values near 0.95 suit large batches.
- The critic lets training proceed before episodes finish.
- Advantages are constants in the actor's loss, and true endings are handled differently from time limits.

The loop still throws its data away after one update. Getting several updates out of each batch without wrecking the policy is the subject of PPO.
