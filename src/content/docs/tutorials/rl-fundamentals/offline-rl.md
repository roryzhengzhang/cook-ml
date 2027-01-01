---
title: "Offline RL"
description: "Learning from a fixed log of past decisions: invented values, staying close to the data, expectiles, conservative critics and offline evaluation."
sidebar:
  order: 13
  label: "Offline RL"
lastUpdated: 2026-12-31
---

Many organizations already have years of recorded decisions and their results, such as a hospital's treatment records or a delivery company's log of every route its drivers took and how long it lasted. This data says a lot about which decisions work, and in many of these settings an untrained agent would never be allowed to experiment.

**Offline RL** learns a policy from a fixed dataset of states, actions, rewards and next states, without collecting anything new. [Off-policy methods](/tutorials/rl-fundamentals/continuous-control/#values-for-off-policy-data) such as SAC already learn from old data, so it may seem that we could fill the replay buffer with the log and press start. That usually fails badly, because the agent can never test its guesses.

## Imitation or RL

If the log holds rewards as well as actions, we should be able to do better than copying it. A dataset can contain good parts of bad attempts. For example, one driver knows a fast way to the bridge and then gets lost. Another starts badly and finishes well from the bridge onward. Nobody in the log drove the best full route, and all of its pieces are there.

Combining parts of different attempts is called **stitching**. Value functions make it possible. The value of reaching the bridge is learned from the drivers who finished well, and bootstrapping passes it back to the one who got there fast.

We built a small test of this. Half of the logs start at position 0, reach position 5 and turn back. The other half start at position 4 and walk to the goal at position 8. No log goes from 0 to 8. A policy that copies the actions, with the same frequencies as the data, reaches the goal from position 0 within 12 steps in 18% of attempts. Q-learning restricted to the actions in the data reaches it every time.

## Values outside the data

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/offline-rl/#values-outside-the-data" data-from="During online training" data-to="the error never gets corrected.">Why does overestimation hurt an offline agent more than an online one?</p>
</aside>

Methods in the style of Q-learning ask which action is best, and they consider actions that nobody in the data ever took. For those, the network's answer is a guess. Some guesses will be too high, the maximum picks exactly those, and bootstrapping spreads them around.

During online training this problem limits itself. The agent goes and tries the action it overrated, gets a disappointing reward, and learns. Offline there is no such test, and the error never gets corrected.

![Learned values outside the data](/images/rl-fundamentals/19l-values-outside-the-data.png)

This is a made-up problem with a single decision, and the action is one number. Rewards were recorded only for actions in the shaded range. The network on the left fits the recorded points nicely and then carries the upward trend beyond them. In 20 repetitions the chosen action landed outside the data every time. Its predicted reward averaged 1.58, its true reward averaged $-0.56$, and the best possible was 0.99.

The remedies all express some version of the same advice, which is to be suspicious of actions you have no evidence about. They differ in where they apply it.

## Staying close to the data

The most direct approach is to tell the policy to behave like whoever collected the data, and to let the values guide it only within those limits. This is called a **policy constraint**.

A very simple version adds a behavior cloning term to an off-policy algorithm. [TD3+BC](https://arxiv.org/abs/2106.06860) trains its actor on

$$
\max_\theta\; \mathbb{E}_{(s, a) \sim D}\big[\lambda\, Q(s, \mu_\theta(s)) - (\mu_\theta(s) - a)^2\big]
$$

where $D$ is the dataset, $\mu_\theta(s)$ is the actor's single action as in the section on [deterministic policy gradients](/tutorials/rl-fundamentals/continuous-control/#deterministic-policy-gradients), and $\lambda$ balances improvement against imitation. This $\lambda$ has nothing to do with the one in GAE. Despite being a small change to an existing method, it did about as well as much more complicated ones when it came out.

Staying close to the data helps less when the data is poor. For example, imitating a bad driver limits how good you can get.

## Weighted imitation

We can also keep imitation as it is and change which examples count. Actions that did better than usual get copied eagerly, and the rest are mostly ignored. **Advantage-weighted regression**, or [AWR](https://arxiv.org/abs/1910.00177), does this with an exponential weight.

$$
\max_\theta\; \mathbb{E}_{(s, a) \sim D}\Big[\exp\!\big(A(s, a) / \beta\big)\, \log \pi_\theta(a \mid s)\Big]
$$

The policy only ever trains on actions that are in the data, so it's never asked to trust a value for something unseen. A small $\beta$ focuses on the very best actions. A large one comes close to plain cloning. In code it is the behavior cloning loss times a weight, usually capped so that a few examples don't dominate.

## Implicit Q-learning

Weighted imitation is only as good as its advantages. The simplest ones compare an action with the average behavior in the log, which is safe to estimate but does little stitching. Values of the best behavior would be better, and computing those brings back the maximum over actions. [Implicit Q-learning](https://arxiv.org/abs/2110.06169), or IQL, finds a way to estimate the value of the best action in the data without ever evaluating an action outside it.

The trick is an uneven version of squared error. Ordinary squared error fits the mean. **Expectile regression** charges more for guessing too low than for guessing too high, which pulls the fit toward the top of the range.

$$
\ell_\kappa(u) = \begin{cases} \kappa\, u^2 & \text{if } u > 0 \\ (1 - \kappa)\, u^2 & \text{otherwise} \end{cases} \qquad u = Q(s, a) - V(s)
$$

At $\kappa = 0.5$ both sides count the same and $V$ is the average over the actions in the data. As $\kappa$ goes to 1, $V$ approaches the best of them. The critic then uses $r + \gamma V(s')$ as its target, and the policy is extracted with the advantage weights from the last section.

### Practice: An expectile of two values

Two actions are equally common in the data for some state, and their values are 0 and 10. The best V balances the pull from above against the pull from below.

<details class="cm-steps not-content" data-walkthrough="an-expectile-of-two-values">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> From the mean toward the maximum</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How an uneven loss moves an estimate toward the best action.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The pull from above is κ × (10 − V), and the pull from below is (1 − κ) × V. They balance when V = 10κ.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>At κ = 0.5 the estimate is 5, the ordinary mean.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>At κ = 0.7 it is 7, and at κ = 0.9 it is 9.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The estimate approaches 10 and never goes past it, because no value in the data is higher than 10.</div></li>
</ol>
</details>

That bound is the reason the method is cautious. In a table, the estimate for a state can't go above the highest value given to an action that was taken there. With a neural network the bound is looser. States share the same weights, so an estimate can be pulled up by similar states, and the values of $Q$ it is fitted to can be wrong themselves.

Luck needs some care. In a random environment, a transition can have a high target only because the next state was a lucky one, and an expectile would chase it. IQL avoids this by fitting $V$ to a learned $Q$, which has already averaged over that luck. A very high $\kappa$ is still risky, because $V$ then rests on a few actions and picks up whatever errors $Q$ makes on them.

```python
import numpy as np

def expectile(values, kappa, steps=2000, lr=0.1):
    v = np.mean(values)
    for _ in range(steps):
        u = values - v
        weight = np.where(u > 0, kappa, 1 - kappa)
        v += lr * (weight * u).mean()
    return v

q_values = np.array([0.0, 10.0])
print([round(float(expectile(q_values, k)), 2) for k in (0.5, 0.7, 0.9)])   # [5.0, 7.0, 9.0]
```

## Conservative Q-learning

The methods so far work around a critic that is too optimistic. We can also correct the critic itself. [Conservative Q-learning](https://arxiv.org/abs/2006.04779), or CQL, adds a penalty that pushes values down across all actions and back up for the ones in the data.

$$
\min_\phi\; \text{squared TD error} + \eta\, \Big(\log \sum_a \exp Q_\phi(s, a) - \mathbb{E}_{a \sim D}\big[Q_\phi(s, a)\big]\Big)
$$

Here $\eta$ sets the strength of the penalty. With continuous actions the sum is estimated from sampled ones. The log-sum-exp term acts like a soft maximum, so the penalty presses hardest wherever the critic is most optimistic. If the data mostly contains the actions the critic rates highest, the two terms nearly cancel.

The right side of the figure above uses this penalty. All 20 repetitions now chose an action within the data, with an average true reward of 0.89. The predicted values are lower than the truth, which is the intended direction. Too strong a penalty makes the agent timid and turns the method back into imitation.

## Choosing an offline method

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/offline-rl/#choosing-an-offline-method" data-from="With good demonstrations" data-to="covers the useful actions somewhere.">When is plain behavior cloning a better choice than offline RL?</p>
</aside>

The quality of the data matters more than the choice of algorithm. With good demonstrations and no variety, behavior cloning is hard to beat. Offline RL earns its extra complexity when the data is mixed, has rewards, and covers the useful actions somewhere. If nobody ever took the right action in some state, the log can't confirm that it's right. A network may guess it from similar states, but we have no way to check that guess without trying it.

Judging the result is its own problem. Without running the policy we can't measure its return. Estimating it from the log by [importance sampling](/tutorials/rl-fundamentals/ppo/#importance-sampling) multiplies one ratio per step, and over long episodes the product becomes useless. A learned critic's opinion has the optimism we just spent a chapter worrying about. In practice people compare a few candidates in a small, supervised trial whenever they can, and treat offline scores as a rough filter.

Offline training is often a beginning. A policy learned from logs can keep improving with a modest amount of its own experience. The conservatism that kept it safe can slow that stage down, so it's usually relaxed once new data comes in. The [review by Levine and colleagues](https://arxiv.org/abs/2005.01643) covers the area in depth.

## Key takeaways

- Offline RL learns from a fixed log and can combine good parts of different attempts.
- Critics invent values for actions outside the data, and with no new experience nothing corrects them.
- Policy constraints keep the actor near the data. Advantage weighting copies the better actions more strongly.
- IQL estimates the best value within the data by using an uneven loss. CQL pushes down values that the data doesn't support.
- Coverage decides what can be learned. Evaluation without running the policy is unreliable.

A log can teach more than a policy. It also shows how the world responds to actions, and the next chapter learns that.
