---
title: "Goals, Tasks and Hierarchy"
description: "One agent for many goals: goal-conditioned policies, hindsight relabeling, multi-task RL, meta-RL, hierarchy and transfer from simulation."
sidebar:
  order: 17
  label: "Goals and Tasks"
lastUpdated: 2026-12-31
---

Training a separate agent for every small variation of a job is wasteful. A robot that learned to put a cup on the left shelf, for example, should not have to start over for the right one. Most of what it knows about cups, arms and shelves still applies.

This chapter collects several ways to share what's learned. Each topic has its own large literature, and we'll stick to the main idea behind each.

## Goal-conditioned policies

The simplest way to get many behaviors from one network is to tell it what we want. A **goal-conditioned policy** $\pi(a \mid s, g)$ takes the goal $g$ as an extra input, and its value function $Q(s, a, g)$ does too. The goal could be a position, a picture of the desired result, or a sentence.

The reward can then be generic. It's 1 when the state matches the goal and 0 otherwise, so nobody has to design a reward for each task. Because the networks are shared, learning to reach one place helps with reaching its neighbors.

The drawback is that such a reward is as sparse as it gets. Early on the agent reaches almost none of its goals, so nearly every episode returns 0 and teaches it nothing.

## Hindsight relabeling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/goals-and-tasks/#hindsight-relabeling" data-from="A failed attempt at one goal" data-to="a success to learn from.">How can an agent learn from an episode in which it never reached its goal?</p>
</aside>

A failed attempt at one goal is a successful attempt at another. For example, if you throw a ball at a basket and hit the lamp, you've learned something about how to hit the lamp. [Hindsight experience replay](https://arxiv.org/abs/1707.01495), or HER, stores each transition twice or more. One copy has the original goal. The others pretend that the goal was a state the agent reached at that step or later in the same episode. The reward is then computed again for the new goal, so the step that arrives there gets a 1 and the steps before it get 0. The episode now contains a success to learn from.

Nothing about this is dishonest. The transition really happened, and the reward is computed correctly for the new goal. The method does need an [off-policy algorithm](/tutorials/rl-fundamentals/q-learning/#on-policy-and-off-policy-learning), because the actions were chosen with a different goal in mind. There is a catch when moves have random results. Some of the new goals were reached by luck, and the agent can come to think they're easier to reach than they are.

### Practice: Relabeling one episode

A robot moves along a line and is asked to reach position 5. It starts at 0 and has three moves.

<details class="cm-steps not-content" data-walkthrough="relabeling-one-episode">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One failure turned into data</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How changing the goal creates a useful reward.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The robot moves to 1, 2 and 3 and runs out of time. With the goal at 5, all three rewards are 0.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>We relabel the episode with the goal at 3, the place it ended up.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The transitions are the same. The rewards are now 0, 0 and 1.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The agent learns how to get from 0 to 3. Since the network takes the goal as input, this also says something about getting to 4 and 5.</div></li>
</ol>
</details>

The paper's simplest test is a row of switches. Each move flips one, and the goal is a random pattern. We trained a small DQN on it with and without relabeling.

![Hindsight relabeling on the switch task](/images/rl-fundamentals/19p-hindsight-relabeling.png)

With 6 switches there are only 64 patterns, so the plain agent gets lucky often enough and catches up in the end. With 15 there are 32,768. Averaged over three seeds, the plain agent was still at 0% after 2,400 episodes of practice, and the one with relabeling got to 88%. Three seeds is very few, but a gap this large is hard to blame on luck.

Creating the extra copies takes a few lines.

```python
import random

def relabel(episode, copies=4):
    """episode is a list of (state, action, next_state, goal)."""
    data = []
    for t, (s, a, s2, goal) in enumerate(episode):
        data.append((s, a, s2, goal, float(s2 == goal)))
        for _ in range(copies):
            achieved = random.choice(episode[t:])[2]       # reached at this step or later
            data.append((s, a, s2, achieved, float(s2 == achieved)))
    return data

walk = [(0, 1, 1, 5), (1, 1, 2, 5), (2, 1, 3, 5)]
data = relabel(walk)
print(len(data), sum(d[-1] for d in data if d[3] == 5))   # 15 0.0
```

Relabeling assumes we can tell which goal a state satisfies. That's easy for positions and harder for goals given as sentences.

## Multi-task RL

Goals describe states to reach, and some tasks can't be described that way. Wiping a table, for instance, is about the motion along the way as much as the final state, and it has little in common with opening a drawer. **Multi-task RL** trains one policy on all of them, with a task description as input. Formally this is still a single MDP whose state includes the task, so every algorithm so far applies.

What changes is the difficulty of balancing. Tasks compete for the network's capacity, and their gradients can point in opposite directions. One with large rewards can drown out the rest. It helps to rescale the rewards of each task to a similar size, to practice more on the tasks that lag behind, and to use a larger network.

The payoff is shared experience. Data from one task can be relabeled with the reward of another, as in hindsight relabeling, when the same situation is relevant to both.

## Meta-RL

People get quicker at learning new games after they've learned a few. **Meta-RL** trains for that ability. The agent faces many related tasks and isn't told which one it's in. It is judged on how well it does over several episodes of the same task, including the early ones in which it has to find out.

A neat way to get this is to give the policy a memory, for example with a recurrent network, which passes a set of numbers from each step to the next. Those numbers are kept from one episode to the next within a task and cleared when the task changes. The policy sees its past states, actions and rewards, and ordinary RL trains it across tasks. This is the idea of [RL²](https://arxiv.org/abs/1611.02779). The weights are learned slowly during training. Learning in a new task happens in the memory, with no gradient steps.

For example, when dropped into a new maze, such an agent should spend its first episode looking around and then go straight to the exit in the second. Learning to do that is hard, since looking around only pays off later, and the agent can't use the information well until it has learned how. Methods such as [DREAM](https://arxiv.org/abs/2008.02790) train the exploring and the exploiting parts separately for this reason.

Language models that pick up a task from examples in the prompt look a lot like this. Nothing in their weights changes, and their behavior adapts all the same.

## Hierarchical RL

Long tasks are hard. Rewards are far away, and [random exploration](/tutorials/rl-fundamentals/exploration/#why-random-actions-fail) almost never gets there. People cope by planning in large steps, such as "go to the kitchen", and letting each step take care of its own details.

**Hierarchical RL** does this with two or more levels. A high-level policy picks a subgoal or a skill every so often, and a low-level policy carries it out with individual actions. For example, an hour of work might be twenty decisions for the high level. The low level has a nearby goal and gets frequent feedback.

The split has to come from somewhere. Skills can be written by hand, learned from demonstrations, or discovered by rewarding the agent for behaviors that are easy to tell apart. Learning both levels at once is unstable, because the same subgoal leads to different results as the low level improves.

[SayCan](https://arxiv.org/abs/2204.01691) is a practical example. A language model proposes the next step of a household task, and value functions for the robot's skills say which of the proposals can succeed right now.

## From simulation to reality

Simulators give nearly free experience and never match reality. For example, friction is a little off, the camera is mounted slightly differently, or motors respond late. A policy trained in one exact simulator can learn to depend on its quirks and fall over on the real machine.

**Domain randomization** trains on many versions of the simulator at once, with random friction, masses, lighting and delays. A policy that works in all of them has a good chance of working in reality, which is hopefully just one more variation. Well-known early uses include [locating objects for a robot arm](https://arxiv.org/abs/1703.06907) and [walking robots](https://arxiv.org/abs/1804.10332).

The ranges have to be chosen with care. If they're too narrow, reality falls outside. Too wide, and the policy becomes so cautious that it does nothing well. A policy with memory can do better than a cautious average, because it can work out from the first few steps which version of the world it's in. That makes it a small meta-RL problem.

## Key takeaways

- A goal-conditioned policy takes the goal as an input, so one network can learn many behaviors with one generic reward.
- Hindsight relabeling turns failures into successes at other goals. It needs an off-policy method.
- Multi-task RL is RL with the task as part of the state. Balancing the tasks is the difficult part.
- Meta-RL trains agents that learn within their memory, including how to explore a new task.
- Hierarchies shorten the horizon for both levels.
- Domain randomization prepares a policy for a world that differs from its simulator.

The last chapter steps back from algorithms and looks at how to get any of them to work, and how to tell whether they did.
