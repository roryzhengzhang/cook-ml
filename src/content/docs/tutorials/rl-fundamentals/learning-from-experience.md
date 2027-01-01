---
title: "Learning From Experience"
description: "Estimating values without a model: Monte Carlo averages, temporal difference learning, bootstrapping and n-step returns."
sidebar:
  order: 5
  label: "Learning From Experience"
lastUpdated: 2026-12-31
---

We rarely know the probabilities that govern a problem. What we usually have is experience, or at least the ability to go and get some. When you drive, for example, you don't know the odds of being stuck in traffic on a given road, and you still have a decent sense of how long the trip takes.

This chapter estimates the value of a fixed policy from episodes alone. We don't try to improve the policy yet. Keeping it fixed lets us concentrate on a question that comes back in every deep RL algorithm. Should an estimate wait for the real outcome, or can it learn from another estimate?

## Monte Carlo estimates

A value is an average return, and averages can be estimated by sampling. The **Monte Carlo** method runs the policy to the end of an episode, computes the [return](/tutorials/rl-fundamentals/markov-decision-processes/#returns-and-discounting) from each state it passed through, and moves that state's estimate toward it.

$$
V(s_t) \leftarrow V(s_t) + \alpha\,(G_t - V(s_t))
$$

This is the bandit update with the return as the target. It makes no assumptions about how the environment works, and with enough episodes the estimates converge to the true values when the step size shrinks properly.

Returns are noisy, though. Each one adds up every random event from now until the end, and in a long episode a lot can happen. Two runs from the same state may come out very differently for reasons that have nothing to do with that state. The method also has to wait for the episode to end before it learns anything, which rules out tasks that never do.

## Temporal difference learning

People don't wait for the end before changing their minds. For example, if a 30-minute trip runs into a closed road after ten minutes, you revise your arrival time right there. You haven't arrived yet, so there is no final outcome to learn from. You are updating an old guess with a newer and better informed one.

**Temporal difference** learning, or TD, works this way. After a single step, it uses the reward just received plus the current estimate for the next state as its target.

$$
V(s_t) \leftarrow V(s_t) + \alpha\,\big(r_t + \gamma V(s_{t+1}) - V(s_t)\big)
$$

The bracket is called the **TD error** and is written $\delta_t$. It says how surprising the step was. Once the values are right it averages to zero, and a positive error means the step went better than predicted.

Using one estimate to update another is called **bootstrapping**. Dynamic programming did it too, with the full probabilities. TD does it with whichever next state happened to come up.

### Practice: A delayed trip

Counting minutes left as the value makes the two methods easy to compare. The app first says 30 minutes. After 10 minutes we hit the closed road, and the estimate from that point is 35 minutes. The trip ends up taking 50 minutes in total. The step size is 0.5 and there is no discount.

<details class="cm-steps not-content" data-walkthrough="a-delayed-trip">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One update with each method</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How TD learns before the trip is over.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>TD updates at the closed road. Its target is the 10 minutes already spent plus the 35 still expected, which is 45.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The TD error is 45 − 30 = 15, so the starting estimate moves to 30 + 0.5 × 15 = 37.5 minutes.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Monte Carlo waits until arrival. Its target is the real total of 50 minutes.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The error is 50 − 30 = 20, so its estimate moves to 30 + 0.5 × 20 = 40 minutes.</div></li>
</ol>
</details>

Monte Carlo used the true outcome. TD used a guess that was 5 minutes short, but it had that guess 40 minutes sooner.

## Bias and variance of the targets

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/learning-from-experience/#bias-and-variance-of-the-targets" data-from="The Monte Carlo return is correct on average" data-to="everything after the first step.">Which target is biased, and which one is noisy?</p>
</aside>

Each target has its own way of being wrong. The Monte Carlo return is correct on average, but it can vary wildly from run to run. That spread is called **variance**. The TD target is only as good as the current estimate of the next state, so early in training it can be off even on average, which is called **bias**. Its variance is low, since it contains the randomness of a single step and the estimate has already averaged over everything after the first step.

The two can disagree even with unlimited passes over the same data. Sutton and Barto give an example of this. Suppose we have seen eight episodes. One of them went from state A to state B and ended, with no reward anywhere. The other seven started in B, and six of them ended with a reward of 1.

Everyone agrees that B is worth $6/8 = 0.75$. For A, Monte Carlo says 0, because the only return ever seen from A was 0. TD says 0.75. It noticed that A leads to B, and B is worth 0.75. If the state really is Markov, TD's answer is the better bet for future episodes. It has worked out something about how the states connect, and the plain average of returns ignores that.

If the state is missing information, TD's reasoning can lead it astray. Maybe passing through A really does ruin your chances in B. Only the Monte Carlo estimate would pick that up.

## N-step returns

Nothing forces us to pick between one real reward and all of them. We can use a few real rewards and then hand over to the estimate. The **n-step return** is

$$
G_t^{(n)} = r_t + \gamma r_{t+1} + \cdots + \gamma^{n-1} r_{t+n-1} + \gamma^n V(s_{t+n})
$$

With $n = 1$ this is the TD target. If $n$ reaches past the end of the episode, it is the Monte Carlo return.

To see which length works best, we used a **random walk**, a row of 19 states where each step goes left or right with equal probability. Falling off the left end pays $-1$ and the right end pays $+1$. Each method got ten episodes, its own best step size and 100 repetitions. We measured the error of the values after every episode, as the square root of the average squared miss, and averaged it over the ten. A method that learns faster scores better.

![Value error for different n-step targets](/images/rl-fundamentals/19d-n-step-error.png)

One-step TD has an average error of 0.35. It struggles because the only rewards are at the ends, and with one-step updates the news travels back just one state at a time. With 64 steps, where many of the targets are complete returns, the error rises to 0.42 because of the noise. The best result is in the middle, with an error of 0.27 at $n = 4$. The best $n$ depends on the problem, but a middle value winning is very common.

<details class="cm-collapse" id="td-lambda">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">TD(λ) and eligibility traces</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Rather than picking one $n$, we can average all of them. The **λ-return** weights the n-step returns by powers of a number $\lambda$ between 0 and 1.

$$
G_t^{\lambda} = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_t^{(n)}
$$

The factor $1 - \lambda$ makes the weights add up to one. Setting $\lambda = 0$ leaves only the one-step target, and $\lambda = 1$ gives the full return.

This can be computed without waiting. Each state keeps an **eligibility trace**, a number that jumps when the state is visited and then fades by $\gamma\lambda$ per step. Every TD error is broadcast to all states in proportion to their traces, so recently visited states get most of the credit. The same weighting returns in chapter 9, where it is called generalized advantage estimation.

</details>

## A TD learner in code

The whole method needs a table and a loop. This version learns the values of the random walk, whose true values run evenly from $-0.9$ to $0.9$.

```python
import numpy as np

rng = np.random.default_rng(0)
V = np.zeros(21)            # states 1 to 19, with an ending at each side
alpha = 0.05

for episode in range(5000):
    s = 10
    while 0 < s < 20:
        s2 = s + rng.choice([-1, 1])
        r = {0: -1, 20: 1}.get(s2, 0)
        V[s] += alpha * (r + V[s2] - V[s])      # the ends keep a value of 0
        s = s2

true = np.arange(-9, 10) / 10
print(np.abs(V[1:20] - true).mean().round(2))   # 0.04
```

Terminal states have to keep a value of zero, since nothing comes after them. Forgetting this is one of the most common bugs in RL code. The agent then believes there is more reward to come after the game is over.

## Key takeaways

- Monte Carlo waits for the end of the episode and learns from the real return. It is right on average and noisy.
- TD doesn't wait. It updates after every step from its own estimate of the next state, which cuts the noise and lets mistakes in that estimate through.
- The TD error measures how much better or worse a step went than expected.
- N-step returns mix the two, and a middle length usually does best.
- The value of a terminal state is always zero.

So far the policy has been fixed. An agent that chooses for itself needs to know what each action is worth.
