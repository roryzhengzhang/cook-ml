---
title: "Continuous Control"
description: "Off-policy actor-critic methods for continuous actions: deterministic policy gradients, TD3, maximum entropy RL and soft actor-critic."
sidebar:
  order: 11
  label: "Continuous Control"
lastUpdated: 2026-12-31
---

Real machines give feedback slowly and wear out. For example, a robot arm that practices for a whole day may collect only a hundred thousand steps. PPO would learn from each one for a few passes and then throw it away. Methods that learn from every step many times over are the natural fit, and [replay buffers](/tutorials/rl-fundamentals/deep-q-networks/#replay-buffers) already showed how to do that.

DQN can't be applied directly, though. It picks the action with the highest value by checking all of them, and some actions can't be listed, such as the speed of a robot's motor. This chapter keeps the replay buffer and the Q-function and brings back the actor. Its job now is to find the best action so that we never have to search for it.

## Values for off-policy data

Replaying old data with an actor-critic takes some care. The critic in [Actor-Critic Methods](/tutorials/rl-fundamentals/actor-critic/) estimates $V^\pi(s)$, and its target uses the reward of the action that was taken. In old data that action came from an old policy, so the target describes that policy and the current one may do something else.

An action value avoids this. $Q(s, a)$ takes the action as an input, so it's fine for the action to come from anyone. The only place where the current policy matters is the next step, and there we can ask the current policy what it would do.

$$
y = r + \gamma\, Q_{\bar\phi}(s', a') \qquad a' \sim \pi_\theta(\cdot \mid s')
$$

The bar on $\bar\phi$ marks a [target network](/tutorials/rl-fundamentals/deep-q-networks/#target-networks). The stored transition supplies $s$, $a$, $r$ and $s'$. The next action $a'$ is sampled fresh. Taking it from the buffer would be a bug that is easy to make and hard to notice, because the code runs fine and learns the value of the wrong policy.

## Deterministic policy gradients

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/continuous-control/#deterministic-policy-gradients" data-from="The critic is a network" data-to="uphill in value.">How can an actor improve without the log-derivative trick?</p>
</aside>

The [log-derivative trick](/tutorials/rl-fundamentals/policy-gradients/#the-log-derivative-trick) was needed because we couldn't differentiate the reward with respect to the action. With a learned $Q_\phi(s, a)$ we can. The critic is a network, and its gradient with respect to the action says which way to nudge the action to go uphill in value.

If the actor is a function $\mu_\theta(s)$ that gives one action per state, its objective is simply the critic's opinion of that action.

$$
J(\theta) = \mathbb{E}_{s \sim \text{buffer}}\big[Q_\phi(s, \mu_\theta(s))\big]
$$

The gradient passes through the critic into the actor. Each sample now tells the actor which direction would have been better, where REINFORCE only learns whether the action it happened to try was good. That makes this gradient far less noisy, as long as the critic's slope can be trusted.

The algorithm built on this is [DDPG](https://arxiv.org/abs/1509.02971), short for deep deterministic policy gradient. It uses a replay buffer, slowly updated target networks, and a little random noise added to the actions for exploration.

## Twin critics

An actor that climbs the critic will find its mistakes. Wherever the critic is too optimistic, the actor moves there, and those inflated values feed into the next targets. It's the [maximization bias](/tutorials/rl-fundamentals/q-learning/#maximization-bias) again, with an optimizer actively looking for errors. DDPG is known for training that goes well and then falls apart.

[TD3](https://arxiv.org/abs/1802.09477) adds three fixes. It trains two critics and uses the smaller of their two values in the target, so an error has to fool both to get through. It updates the actor less often than the critics, which gives the critics time to settle. And it adds a small amount of noise to the next action in the target, so a narrow spike in the critic gets averaged out.

Taking the minimum makes the values somewhat too low. That is the safer direction, because the actor avoids actions that look worse than they are and never goes there to exploit the error.

## Maximum entropy RL

Exploring by adding noise to a fixed action treats all directions alike. It would be better for the policy itself to stay open to several options while they look equally good. **Maximum entropy** RL puts this in the objective. The agent is paid for its rewards and also for being unpredictable.

$$
J(\pi) = \mathbb{E}\Big[\sum_t \Big(r_t + \beta\, \mathcal{H}\big(\pi(\cdot \mid s_t)\big)\Big)\Big]
$$

Here $\mathcal{H}$ is the entropy of the policy in that state, and the **temperature** $\beta$ sets how much randomness is worth. Papers usually call it $\alpha$, which we've been using for step sizes.

With two actions worth 1 and 0, the best policy under this objective is a softmax of the values divided by the temperature. At $\beta = 1$ it picks the better action 73% of the time. At $\beta = 0.2$ that becomes 99%. A policy like this commits when the values differ clearly and keeps its options open when they don't.

## Soft actor-critic

[Soft actor-critic](https://arxiv.org/abs/1801.01290), or SAC, combines the ideas so far. It has a random actor, twin critics, a replay buffer and the entropy bonus. We describe the [later version](https://arxiv.org/abs/1812.05905), which dropped a separate network for state values and learned to tune the temperature. The critic target includes the bonus for the next state.

$$
y = r + \gamma \Big[\min_{i=1,2} Q_{\bar\phi_i}(s', a') - \beta \log \pi_\theta(a' \mid s')\Big] \qquad a' \sim \pi_\theta(\cdot \mid s')
$$

The term $-\log \pi_\theta(a' \mid s')$ is large when the sampled action was unlikely, and its average is the entropy.

The actor is trained through the critic, which raises the question of how to take a gradient through a random sample. The answer is the **reparameterization trick**. The network gives a mean and a standard deviation, we draw noise $\xi$ from a standard bell curve, and the action is

$$
a = \tanh\big(\mu_\theta(s) + \sigma_\theta(s)\, \xi\big)
$$

The randomness now comes from outside the network, so the gradient flows through the mean and the standard deviation. The $\tanh$ keeps actions within the motor's limits. Squashing also changes the probabilities. Near the limits, $\tanh$ packs many raw values into a small range, so the density there goes up. The term `log(1 - action ** 2)` in the code below accounts for that.

The temperature can be tuned automatically. We choose how much entropy we'd like the policy to have and adjust $\beta$ up or down to hold it there. For continuous actions entropy can be negative, because it is measured on a density and a narrow bell curve has a density above 1. A common target is $-1$ per action dimension, which still leaves the policy a little random.

```python
import torch

def sample_action(actor, state):
    mean, log_std = actor(state).chunk(2, dim=-1)
    dist = torch.distributions.Normal(mean, log_std.clamp(-5, 2).exp())
    raw = dist.rsample()                                  # keeps the gradient
    action = torch.tanh(raw)
    log_prob = dist.log_prob(raw) - torch.log(1 - action ** 2 + 1e-6)
    return action, log_prob.sum(dim=-1, keepdim=True)

def sac_losses(actor, q1, q2, target_q1, target_q2, beta, batch, gamma=0.99):
    s, a, r, s2, done = batch
    with torch.no_grad():
        a2, log_prob2 = sample_action(actor, s2)          # fresh, never from the buffer
        next_input = torch.cat([s2, a2], dim=1)
        next_q = torch.min(target_q1(next_input), target_q2(next_input))
        y = r + gamma * (1 - done) * (next_q - beta * log_prob2)
    taken = torch.cat([s, a], dim=1)
    critic_loss = ((q1(taken) - y) ** 2).mean() + ((q2(taken) - y) ** 2).mean()

    new_a, log_prob = sample_action(actor, s)
    proposed = torch.cat([s, new_a], dim=1)
    actor_loss = (beta * log_prob - torch.min(q1(proposed), q2(proposed))).mean()
    return critic_loss, actor_loss
```

Each loss should update only its own network. The actor's loss passes gradients through the critics, so the critics' optimizer has to ignore them.

## Sample efficiency and wall-clock time

To see what reusing data buys, we trained SAC and PPO on **Pendulum**, where a motor too weak to lift a pendulum directly has to swing it up and hold it there. Scores are negative, and a good policy averages around $-150$.

![SAC and PPO on the pendulum task](/images/rl-fundamentals/19j-sac-and-ppo.png)

We ran five seeds of each with settings that suited each method, including a shorter discount for PPO. SAC first passed $-250$ after about 3,500 steps, though it dipped below that again twice. PPO needed about 33,000. Its curve is smoothed over 20 episodes, which accounts for a small part of the gap. SAC makes a gradient update for every step it takes, each on a batch drawn from everything it has seen.

Steps in the environment aren't the only cost. Those updates take computing time, and PPO can spread its collection over thousands of simulated copies. When a simulator is fast, PPO often finishes first on the clock despite using far more steps.

| Situation | Reasonable first choice |
| --- | --- |
| Fast simulator, lots of parallel copies | PPO |
| Real hardware or a slow simulator | SAC |
| A few discrete actions, data to reuse | DQN and its variants |
| Existing logs and no new data | The offline methods in chapter 13 |

Making more than one update per step learns even faster from little data, up to a point. Beyond that the critic overfits the small buffer and its values drift upward. Averaging over more critics or resetting networks now and then pushes that limit further out.

## Key takeaways

- A critic $Q(s, a)$ can be trained on old data, because the action is an input and the next action is sampled from the current policy.
- With continuous actions, the actor learns by following the critic's gradient uphill.
- Actors exploit errors in the critic. Taking the smaller of two critics keeps the values from inflating.
- SAC also rewards randomness, so the policy keeps exploring while several actions look equally good.
- Off-policy methods need fewer environment steps, and on-policy methods are often faster when simulation is cheap.

Every agent so far has started from nothing and learned by trying things. The next part of the tutorial looks at other sources of knowledge, beginning with people who already know how to do the task.
