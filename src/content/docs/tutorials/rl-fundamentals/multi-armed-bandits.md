---
title: "Multi-Armed Bandits"
description: "Choosing between options with unknown payoffs: action values, epsilon-greedy, optimism, Thompson sampling, regret and contextual bandits."
sidebar:
  order: 1
  label: "Bandits"
lastUpdated: 2026-12-31
---

Learning from data usually assumes that somebody else collected the data. An agent that has to act is in a stranger position. It only finds out about the choices it makes, so how it behaves today decides what it can know tomorrow.

That creates a tension that runs through all of reinforcement learning. Picking the option that looks best earns reward now. Trying something uncertain might reveal a better option, and it might waste the turn. Nobody tells the agent which of the two it should be doing.

This chapter studies the smallest problem that has this tension. There is one decision, repeated many times, and nothing carries over from one round to the next. Later chapters add consequences that last. The ideas here stay useful throughout, because most agents in this tutorial have to decide when to stop trusting their current favorite.

## The bandit problem

A single repeated choice is enough to study learning by trial. A **multi-armed bandit** is a set of options, called arms, that each pay out a random amount. The name comes from slot machines. On every round the agent picks one arm, sees that arm's payoff, and learns nothing about what the others would have paid.

For example, think about lunch in a new neighborhood with ten restaurants. Each has some average quality you don't know. Any single meal can be better or worse than that average, so one bad dish doesn't settle the matter.

We write $a$ for an **action**, the arm that was picked, and $r$ for the **reward** that came back. The true average reward of an arm is its **action value**

$$
q(a) = \mathbb{E}[r \mid a]
$$

where $\mathbb{E}$ means the average over many tries. If the agent knew $q$, it would pick the arm with the highest value every time and there would be nothing to learn.

In supervised learning, where a model learns from examples labeled with the right answer, we would be told the best arm after each round. Here the feedback only says how good our own pick was. A meal you enjoyed doesn't tell you whether the place next door was better.

## Action values

Since the true averages are hidden, the agent keeps its own estimate for each arm. The natural one is the average of the rewards that arm has paid so far. We call it $Q(a)$, with a capital letter to mark it as an estimate of $q(a)$.

Storing every reward just to average them would be wasteful. The average can be updated one reward at a time. If $N$ counts how often the arm has been picked, including this time, then

$$
Q \leftarrow Q + \frac{1}{N}\,(r - Q)
$$

The bracket is the gap between what happened and what we expected. The estimate moves part of the way toward the new reward, and the steps shrink as evidence piles up. Three meals rated 4, 2 and 5 take the estimate from 4 to 3 to 3.67, which is the plain average of the three.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/multi-armed-bandits/#action-values" data-from="Restaurants change their chefs" data-to="fades away over time.">Why would an agent keep using a fixed step size when 1/N gives the exact average?</p>
</aside>

Restaurants change their chefs, and then old meals are misleading. With a fixed step size $\alpha$ in place of $1/N$, the influence of each old reward fades away over time. The estimate never settles completely, and that is what you want when the thing being estimated keeps moving.

$$
Q \leftarrow Q + \alpha\,(r - Q)
$$

Almost every learning rule in the next several chapters has this shape. An old estimate moves a small step toward a **target**. The chapters differ mostly in what they use as the target.

## Epsilon-greedy

Estimates alone don't say how to choose. The obvious rule is to take the arm with the highest estimate, which is called acting **greedily**. Its weakness is that an unlucky first impression can last forever. If the best restaurant serves you one bad meal, its estimate drops below the others, and a greedy agent never goes back to find out it was a fluke.

**Exploration** means choosing something other than the current favorite in order to learn. **Exploitation** means cashing in on what you already believe. The simplest way to mix them is **epsilon-greedy**. With a small probability $\varepsilon$ the agent picks an arm at random, and the rest of the time it is greedy.

The method is crude but often good enough in practice. Its exploring never gets any smarter, though. With $\varepsilon = 0.1$ it still spends one pick in ten on a random arm after a thousand rounds, including arms it has every reason to think are terrible. Lowering $\varepsilon$ over time helps, but someone has to choose how fast.

## Upper confidence bounds

Exploration is worth most where we know least. An arm tried twice could easily be much better than its average suggests. One tried five hundred times could not. A good rule should treat those two differently even when their averages match.

**Upper confidence bound** methods, or UCB, do this by adding a bonus for uncertainty. At round $t$ the agent picks the arm with the highest

$$
Q(a) + c\sqrt{\frac{\ln t}{N(a)}}
$$

where $N(a)$ is the number of times the arm has been picked and $c$ sets how adventurous the agent is. The square root behaves like the error bar on an average, which shrinks as you collect more samples. The $\ln t$ on top grows slowly, so an arm that has been ignored for a long time eventually gets another look.

This is often described as **optimism in the face of uncertainty**. The agent acts as if each arm were as good as it could plausibly be. Either the arm really is that good, or the agent finds out it isn't and the bonus shrinks.

### Practice: Two restaurants

The bonus can send us to the place with the lower average. Here are two restaurants after 55 lunches, with c = 1.

<details class="cm-steps not-content" data-walkthrough="two-restaurants">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Choosing by upper confidence bound</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the uncertainty bonus changes which option looks best.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The familiar place averages 3.6 over 50 visits. Its bonus is the square root of ln(55) / 50, which is about 0.28.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The new place averages 3.2 over 5 visits. Its bonus is the square root of ln(55) / 5, which is about 0.90.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The two totals are 3.6 + 0.28 = 3.88 and 3.2 + 0.90 = 4.10, so the next lunch is at the new place.</div></li>
</ol>
</details>

If the next few meals there are mediocre, both its average and its bonus fall, and the familiar place wins again.

## Thompson sampling

Another way to handle uncertainty is to keep a whole range of beliefs about each arm and let chance pick among them. **Thompson sampling** stores a probability distribution over each arm's true value. On every round it draws one random value per arm from those distributions and picks the arm with the highest draw.

The draws for a familiar arm hardly vary. For an arm with little evidence they are spread out, so now and then it comes out on top and gets tried. As evidence arrives the distributions narrow, and the random choices settle down by themselves.

In effect, each arm gets picked about as often as the agent believes it might be the best one. That's a sensible way to spend attention, and there is no exploration rate to tune. You do have to start from some prior belief, and updating the beliefs exactly is only easy for simple kinds of reward.

## Regret

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/multi-armed-bandits/#regret" data-from="Regret adds up" data-to="knowing the best arm.">What does regret measure, and why can&#x27;t a real agent compute its own?</p>
</aside>

To compare strategies we need to count what the learning itself cost. **Regret** adds up, round by round, the gap between the average reward of the arm that was picked and the average reward of the best arm. It is what the agent lost against a score that an all-knowing agent would have earned. A real agent can't compute it, since that would take knowing the best arm. In a simulation we can.

We made 2,000 random problems with ten arms each. The true values were drawn from a bell curve with standard deviation 1, and each reward had noise of the same size added. Every strategy played 1,000 rounds on each problem, and every estimate started at 0.

![Four strategies on ten-armed bandits](/images/rl-fundamentals/19a-bandit-strategies.png)

| Strategy | Regret after 1,000 rounds | Best arm on the last round |
| --- | --- | --- |
| Greedy | 522 | 35% |
| Epsilon-greedy, 0.1 | 234 | 80% |
| UCB, c = 1 | 61 | 92% |
| Thompson sampling | 68 | 92% |

Greedy locks onto a decent arm early and pays the same price on every later round, which is why its regret is a straight line. Epsilon-greedy finds the best arm more often but keeps paying for random picks. The other two slow down as they become sure, and their curves flatten.

Thompson sampling had an advantage here. Its starting beliefs were the same bell curve we drew the true values from, and it was told how noisy the rewards are. UCB's constant was also a reasonable guess for this setup. With a badly chosen constant it can do much worse.

UCB takes only a few lines. This version plays one of these problems and ends up picking the best arm most often.

```python
import numpy as np

rng = np.random.default_rng(0)
true_values = rng.normal(0, 1, 10)
Q, N = np.zeros(10), np.zeros(10)

for t in range(1, 1001):
    untried = np.flatnonzero(N == 0)
    if len(untried):
        a = untried[0]
    else:
        a = np.argmax(Q + np.sqrt(np.log(t) / N))
    r = true_values[a] + rng.normal()
    N[a] += 1
    Q[a] += (r - Q[a]) / N[a]

print(true_values.argmax(), N.argmax())   # 6 6
```

## Contextual bandits

In most real choices there is something to look at before deciding. A news site knows a little about the reader, and the best headline for one reader is the wrong one for another. A **contextual bandit** shows the agent a context $x$ before each round, and the value of an arm now depends on it, $q(x, a)$.

With a handful of contexts we could keep a separate table for each. With many, we need a model that predicts reward from the context and the arm, which brings back ordinary supervised learning. The difference is in the data. The model only ever sees rewards for the headlines it chose to show, so its blind spots come from its own past choices.

One thing is still missing. Showing a headline doesn't change who arrives next. When an action also changes the situation the agent will face afterward, picking the best immediate reward can be a mistake.

## Key takeaways

- A bandit agent sees the reward only for the arm it picked, so its choices decide what it learns.
- Estimates move a step toward each new target. Shrinking steps give an average, and a fixed step size keeps up with a world that changes.
- Acting greedily can lock in a bad first impression. Epsilon-greedy fixes that at a constant cost.
- UCB and Thompson sampling aim their exploration at the arms they are unsure about, and they explore less as the evidence builds up.
- Regret measures how much reward was lost compared with always picking the best arm.
- A contextual bandit sees the situation before choosing, but its choice still has no effect on the next situation.

The next chapter removes that last restriction. Actions will have consequences, and the agent will have to plan for them.
