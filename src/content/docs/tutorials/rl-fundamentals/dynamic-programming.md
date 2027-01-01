---
title: "Dynamic Programming"
description: "Computing values and optimal policies when the environment is known: Bellman equations, policy evaluation, policy iteration and value iteration."
sidebar:
  order: 4
  label: "Dynamic Programming"
lastUpdated: 2026-12-31
---

Trying every possible plan is hopeless even for small problems. For example, four moves and twenty steps already give about a trillion sequences. What saves us is that plans overlap. Two routes through the same intersection, for instance, share the same best way home from there. That part only has to be worked out once.

Dynamic programming makes use of that overlap. It needs a complete description of the environment, including every probability, and few real problems come with one. We study it anyway because the learning methods in later chapters do the same computation with samples in place of known probabilities.

## The Bellman equation

Averaging over every possible future sounds like an endless calculation. It becomes manageable because the future from the next state on is already summed up by that state's value. Taking $G_t = r_t + \gamma G_{t+1}$ from the section on [returns and discounting](/tutorials/rl-fundamentals/markov-decision-processes/#returns-and-discounting) and averaging both sides gives the **Bellman equation**.

$$
V^\pi(s) = \sum_a \pi(a \mid s) \Big[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V^\pi(s') \Big]
$$

In words, the value of a state is the average immediate reward plus the discounted average value of wherever you end up. There is one such equation for every state, and each refers to its neighbors. A correct set of values is one where all of them agree.

Take the [bus stop](/tutorials/rl-fundamentals/markov-decision-processes/#transitions-and-rewards) and the policy of always waiting, with a bus arriving in any given minute with probability 0.25. There is no discount here, so $\gamma = 1$. Every minute costs 1. Then either the bus comes, costing 3 more, or we're back where we started.

$$
V = -1 + 0.25 \times (-3) + 0.75 \times V
$$

Solving for $V$ gives $0.25\,V = -1.75$, so $V = -7$. Waiting costs 7 minutes on average, which beats the 10-minute walk. The unknown appears on both sides because the equation only states what the number has to be.

## Policy evaluation

With thousands of states, solving all the equations at once gets expensive, and there is an easier way. Start with any guess for the values. Then go through the states and replace each value with the right-hand side of its Bellman equation, computed from the current guesses. Repeat until the numbers stop changing. This is called **iterative policy evaluation**, and one pass over the states is a **sweep**.

Early sweeps are built on bad guesses, so it isn't obvious that this should work. The real rewards in each update are correct, though, and the guessed part is multiplied by $\gamma$. With $\gamma$ below 1, each sweep leaves at most a fraction $\gamma$ of the worst error, so wrong starting values are gradually forgotten. Without a discount, the sweeps still settle if the policy is sure to finish every episode eventually, because the part of each value that rests on guesses keeps getting smaller.

<details class="cm-collapse" id="contraction">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Why the sweeps converge</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Let $U$ and $W$ be two different guesses, and let $T$ be one sweep. Both get the same rewards, which cancel in the difference, so for every state

$$
\begin{aligned}
|(TU)(s) - (TW)(s)| &\le \gamma \sum_{a, s'} \pi(a \mid s)\, p(s' \mid s, a)\, |U(s') - W(s')| \\
&\le \gamma \max_{s'} |U(s') - W(s')|
\end{aligned}
$$

The last step holds because an average can't be larger than the largest value in it. Choosing $W = V^\pi$, which a sweep leaves unchanged, shows that the distance to the true values shrinks by $\gamma$ per sweep. An operation like this is called a **contraction**. The same argument works for the version with a maximum in it, which value iteration uses below. With $\gamma = 1$ this argument no longer works, and we need a condition on the episodes instead. To evaluate one policy, that policy has to be sure to finish. Value iteration asks for less. At least one policy must be sure to finish, and any policy that might go on forever must have a return of minus infinity from some state. The grid world later in this chapter is such a case. An agent could push against a wall forever, but it would pay 1 for every move.

</details>

## Policy improvement

Knowing how good a policy is also shows how to make it better. Suppose we have $V^\pi$. In each state we can look one step ahead and ask which action leads to the highest total.

$$
\pi'(s) = \arg\max_a \Big[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V^\pi(s') \Big]
$$

Here $\arg\max$ means "the action that gives the maximum". The new policy is greedy with respect to the old values. The **policy improvement theorem** says it's at least as good as the old one in every state. Switching one action helps if you return to the old policy afterward, and switching everywhere only adds to the gain.

Repeating the two steps gives **policy iteration**. We evaluate the policy, improve it, evaluate the new one, and so on. When an improvement step changes nothing, the policy is optimal. This tends to take surprisingly few rounds, though each round contains a full evaluation.

## Value iteration

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/dynamic-programming/#value-iteration" data-from="There is no need to evaluate a policy precisely" data-to="before the values have settled.">Why can value iteration skip the full evaluation step?</p>
</aside>

There is no need to evaluate a policy precisely if we're about to replace it. The best action is often clear long before the values have settled. **Value iteration** takes this to the limit and does a single sweep between improvements, which folds both steps into one update.

$$
V(s) \leftarrow \max_a \Big[ r(s, a) + \gamma \sum_{s'} p(s' \mid s, a)\, V(s') \Big]
$$

When the values stop changing, the two sides are equal. That equation is the **Bellman optimality equation**, and the values that satisfy it are $V^*$. Acting greedily on them gives an optimal policy.

### Practice: Three sweeps at the bus stop

Starting from a guess of zero shows how the values find their way down. The bus comes with probability 0.25, the ride costs 3, and walking costs 10.

<details class="cm-steps not-content" data-walkthrough="three-sweeps-at-the-bus-stop">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Value iteration by hand</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How repeated updates approach the true value of waiting.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The first guess is V = 0. Waiting gives −1 + 0.25 × (−3) + 0.75 × 0 = −1.75, and walking gives −10, so the new V is −1.75.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The second sweep gives −1 + 0.25 × (−3) + 0.75 × (−1.75) ≈ −3.06.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The third sweep gives −1 + 0.25 × (−3) + 0.75 × (−3.06) ≈ −4.05.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Each sweep closes a quarter of the remaining gap to −7, so the value creeps toward −7 and never passes it.</div></li>
</ol>
</details>

![Value iteration at the bus stop](/images/rl-fundamentals/19c-bus-stop-value-iteration.png)

Waiting was the better choice from the very first sweep, while the value itself took about twenty sweeps to look right. If the bus came only one minute in ten, waiting forever would cost 13 on average, and the maximum would switch to walking at $-10$.

For a general MDP stored in arrays, value iteration is a short loop.

```python
import numpy as np

def value_iteration(P, R, gamma=1.0, tol=1e-9):
    """P[s, a, s2] are transition probabilities and R[s, a] expected rewards."""
    V = np.zeros(len(R))
    while True:
        Q = R + gamma * P @ V
        new = Q.max(axis=1)
        if np.abs(new - V).max() < tol:
            return new, Q.argmax(axis=1)
        V = new

# States: 0 = bus stop, 1 = home. Actions: 0 = wait, 1 = walk.
P = np.zeros((2, 2, 2))
P[0, 0] = [0.75, 0.25]
P[0, 1] = [0, 1]
P[1, :] = [0, 1]
R = np.array([[-1 + 0.25 * -3, -10], [0, 0]])

V, policy = value_iteration(P, R)
print(V.round(3), policy[0])   # [-7.  0.] 0
```

## Planning under uncertainty

Randomness in the environment changes which plan is best, and the optimal plan can look odd until you see why. A **grid world** is a handy place to watch this. The agent starts in the bottom left corner, moves one cell at a time, pays 1 per move except for the move into the goal, and loses 100 if it falls off the cliff, which ends the episode.

![Optimal values and moves beside a cliff](/images/rl-fundamentals/19c-grid-world-values.png)

When moves always work, walking right along the edge is the shortest path and there's no reason to avoid it. In the right-hand grid, one move in five slips to one of the two sides, and the best policy backs away from the cliff before heading for the goal. The detour costs extra steps. It avoids most of the risk of losing 100.

The start cell has the strangest arrow. It points left, into the wall. Moving up from there would slip right, over the edge, one time in ten. Pushing against the wall can only slip up or down, so the agent stands there safely until a lucky slip carries it upward. It waits ten steps on average and thinks that's a fair price. We never told it about this trick. It came out of the arithmetic, which is also how agents find loopholes in badly written rewards.

## Generalized policy iteration

Policy iteration and value iteration are two ends of a range. In between, we can do a few sweeps per improvement, or update states in any order we like and skip the ones that never come up. As long as every state that matters keeps getting updated, the process still arrives at the optimal values.

This back and forth, in which values chase the current policy and the policy chases the current values, is called **generalized policy iteration**. Almost every algorithm in the remaining chapters is a version of it. They replace the exact sweep with something that can be done from experience.

Two things keep us from using dynamic programming everywhere. It needs the transition probabilities, and it visits every state. That's out of reach for backgammon, for example, which has around $10^{20}$ positions, and a robot's joint angles don't even form a list. Chapters 5 and 6 remove the first obstacle and chapter 7 starts on the second.

## Key takeaways

- The Bellman equation says that a state's value is the expected reward plus the discounted value of the next state.
- Repeating Bellman updates from any starting guess leads to the true values, as long as there is a discount or the policy is sure to finish its episodes.
- Acting greedily on a policy's values gives a policy that is at least as good.
- Value iteration combines evaluation and improvement in one update with a maximum in it.
- When actions are unreliable, the best plan can give up some speed to stay away from disaster.
- All of this needs a known environment with a manageable number of states.

The next chapter gives up the known probabilities. The agent has to estimate values from what happens to it.
