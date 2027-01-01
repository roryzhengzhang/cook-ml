---
title: "Markov Decision Processes"
description: "The language of sequential decisions: states, actions, transitions, policies, returns, discounting and value functions."
sidebar:
  order: 2
  label: "Decision Processes"
lastUpdated: 2026-12-31
---

A good decision often looks bad in the moment. Studying tonight costs an evening and pays off next week. Sacrificing a chess piece loses material and may win the game twenty moves later. Judging actions by their immediate reward gets both of these wrong.

To reason about delayed consequences we need a precise way to say what the situation is, what the agent can do about it, and how the situation changes as a result. Once that is written down, questions like "how good is it to be here?" have exact answers.

The description in this chapter is used by every method that follows, from tables worked out by hand to neural networks that control robots. Most of it is vocabulary, and a bus stop and a few short episodes will give the words something to refer to.

## The agent loop

Sequential problems have two sides that take turns. The **agent** makes the decisions. The **environment** is everything else, including parts of the agent's own body if it's a robot. The environment shows the agent a situation, the agent acts, and the environment answers with a reward and a new situation.

![The agent and its environment](/images/rl-fundamentals/19b-agent-loop.png)

The situation at step $t$ is the **state** $s_t$, the choice is the action $a_t$, and the reward that follows is $r_t$. One run from a starting state to an ending is an **episode**. A game of chess is an episode. So is one attempt at parking a car. Some tasks, such as keeping a building at a comfortable temperature, never end and are called **continuing** tasks.

The environment isn't obliged to be fair or predictable. It can respond randomly, and the reward can stay at zero for hundreds of steps before anything happens.

## States and observations

Planning ahead only works if the state contains what matters for the future. A state has the **Markov property** when knowing it makes the earlier history useless for predicting what comes next. A chess position nearly qualifies, since it doesn't matter how the pieces got there. A few rules, such as castling, do depend on history, so that information has to be stored with the board.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/markov-decision-processes/#states-and-observations" data-from="A single photo of a ball in the air" data-to="which way it is going.">Why is one video frame usually a poor state for a ball game?</p>
</aside>

What the agent sees is often less than the full state. A single photo of a ball in the air shows where it is and hides which way it is going. We call what the agent receives an **observation**, written $o_t$, and a problem where observations leave things out is **partially observed**. Common fixes are to stack several recent frames together or to give the agent a memory that summarizes what it has seen.

Defining the state is a design decision. If the state leaves out the battery level, no algorithm can learn to recharge in time. For the next few chapters we assume the agent sees a good state.

## Transitions and rewards

With states and actions in place, the environment can be described by two things. The **transition probabilities** $p(s' \mid s, a)$ say how likely each next state $s'$ is after taking action $a$ in state $s$. The **reward function** $r(s, a)$ says how much reward to expect for that step.

States, actions, transitions and rewards together make a **Markov decision process**, or MDP. Most definitions also include a discount factor, which comes up below.

Here is one we'll use again in the next chapter. You are at a bus stop and want to get home while losing as few minutes as possible.

| Action | What happens | Reward |
| --- | --- | --- |
| Walk | You get home | $-10$ |
| Wait, and the bus comes (probability $p$) | You ride home | $-1$ for the wait, $-3$ for the ride |
| Wait, and no bus comes (probability $1-p$) | You are still at the stop | $-1$ |

There is only one state where a decision is needed, and the problem is already interesting. Waiting one more minute always costs something, and whether it's worth it depends on how the future plays out.

The reward is how we tell the agent what we want, and agents take it literally. A vacuum robot that is paid for each bit of dirt it picks up could do very well by dumping the dirt out and collecting it again. It's safer to reward the outcome you care about than the behavior you imagine will lead there. Chapter 14 looks at what to do when the outcome is hard to write down.

## Policies

The thing we're trying to find is a way of behaving. A **policy** $\pi$ maps each state to a choice of action. It can be **deterministic**, always doing the same thing in the same state, or **stochastic**, giving each action a probability $\pi(a \mid s)$.

Randomness is useful for more than exploration. Always throwing rock is a terrible plan in rock paper scissors, and any fixed plan can be figured out by an opponent. In a fully observed MDP with no opponent, though, there is always a deterministic policy that is as good as any other.

Running a policy produces a **trajectory**, the sequence of states, actions and rewards $s_0, a_0, r_0, s_1, a_1, r_1, \dots$ Its probability multiplies the policy's choices with the environment's responses.

$$
p_\pi(s_0, a_0, s_1, \dots) = p(s_0) \prod_{t} \pi(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
$$

The agent only controls the $\pi$ factors. Changing them changes which states get visited, and so the data the agent sees depends on the policy it is following. The training data keeps changing as the agent improves, which doesn't happen when a model learns from a fixed dataset.

## Returns and discounting

Since rewards are spread over time, we need one number to sum up how well things went from some point on. The **return** $G_t$ adds the rewards from step $t$ onward. Usually each later reward is counted a little less than the one before.

$$
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots
$$

The **discount factor** $\gamma$ is between 0 and 1. With $\gamma = 0$ the agent only cares about the next reward. Close to 1, it is patient.

![Weight on future rewards](/images/rl-fundamentals/19b-discount-weights.png)

A rough guide is that the agent looks about $1/(1-\gamma)$ steps ahead. That makes 10 steps for $\gamma = 0.9$ and 100 steps for $\gamma = 0.99$. With $\gamma = 0.9$, a reward 100 steps away is multiplied by about 0.00003. If nothing else is on offer, the best policy still walks toward it, because a tiny reward beats none. But almost any nearer reward or cost outweighs it, and a signal that small is easily lost when the values have to be learned from noisy experience.

Discounting is partly a convenience. In a task that never ends, the plain sum could be infinite, and the discount keeps it finite. It can also stand for a chance of $1-\gamma$ that everything stops after each step. In short episodes with a clear ending, $\gamma = 1$ is fine.

The return has a property that the rest of the tutorial leans on. Everything after the first reward is itself a return, starting one step later.

$$
G_t = r_t + \gamma G_{t+1}
$$

### Practice: Return of a four-step episode

Working backward from the end is the easy way to compute returns. An episode gives rewards −1, −1, −1 and 10, and the discount is 0.9.

<details class="cm-steps not-content" data-walkthrough="return-of-a-four-step-episode">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Returns computed backward</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How each return is built from the one after it.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The last step has nothing after it, so its return is 10.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>One step earlier the return is −1 + 0.9 × 10 = 8.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The step before that gives −1 + 0.9 × 8 = 6.2.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>At the start the return is −1 + 0.9 × 6.2 = 4.58.</div></li>
</ol>
</details>

The same loop is a few lines of Python, and it turns up in nearly every RL codebase.

```python
def returns(rewards, gamma):
    G, out = 0.0, []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    return out[::-1]

print([round(g, 2) for g in returns([-1, -1, -1, 10], 0.9)])   # [4.58, 6.2, 8.0, 10.0]
```

## Value functions

A return describes one run, and runs differ because both the policy and the environment can be random. To plan, we want to know what to expect on average. The **state value** $V^\pi(s)$ is the average return when the agent starts in state $s$ and follows policy $\pi$ from there.

$$
V^\pi(s) = \mathbb{E}_\pi[\,G_t \mid s_t = s\,]
$$

The subscript on $\mathbb{E}_\pi$ says that the actions are chosen by $\pi$.

The **action value** $Q^\pi(s, a)$ is almost the same, except that the first action is fixed to $a$ and the policy takes over afterward. It answers "what if I did this now, and then carried on as usual?"

$$
Q^\pi(s, a) = \mathbb{E}_\pi[\,G_t \mid s_t = s, a_t = a\,]
$$

Chapter 1 used the same name for an arm's average reward. Here it covers everything that follows the action too. $Q^\pi$ is also the true average, and when we later learn an estimate of it we'll write plain $Q$.

State values and action values are linked. Averaging $Q^\pi(s, a)$ over the actions the policy would pick gives $V^\pi(s)$. Their difference is the **advantage**

$$
A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)
$$

which says how much better an action is than the policy's usual behavior in that state. Suppose a policy picks between two actions with equal probability, and they are worth 8 and 4. The state is worth 6, so the first action has an advantage of 2 and the second has $-2$. A positive advantage is a hint about how to improve.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/markov-decision-processes/#value-functions" data-from="Values always belong to a policy." data-to="because the second player will waste it.">Can the same state have two different values?</p>
</aside>

Values always belong to a policy. A winning chess position is worth a lot to a strong player and much less to a beginner, because the second player will waste it. When people speak of the value of a state without naming a policy, they usually mean the **optimal value** $V^*(s)$, the best that any policy could achieve from there.

## Families of methods

The pieces above also organize the field. Methods differ in which of them they learn.

| What is learned | How it is used | Chapters |
| --- | --- | --- |
| Nothing, the MDP is known | Compute the best policy directly | 3 |
| Values | Act by picking the action with the highest value | 4, 5, 6 |
| A policy | Adjust it directly to raise the return | 7 |
| A policy and values | Use the values to improve the policy | 8, 9, 10 |
| A model of the environment | Plan or practice inside the model | 13 |

They also differ in where the data comes from. An agent may gather its own, copy a human, or make do with a fixed log of somebody else's decisions. Chapters 11 and 12 cover the last two.

## Key takeaways

- An MDP consists of states, actions, transition probabilities and rewards. The state should contain everything that matters for the future.
- A policy chooses actions. Changing it also changes which states the agent visits, so the training data shifts as the agent learns.
- The return adds up rewards over time, with later ones discounted by $\gamma$. An agent looks roughly $1/(1-\gamma)$ steps ahead.
- $V^\pi(s)$ is the average return from a state, and $Q^\pi(s, a)$ fixes the first action. The advantage is the difference between them.
- A value is only meaningful together with the policy that will act afterward.

With the whole MDP known, all these values can be computed exactly, and that is what dynamic programming does.
