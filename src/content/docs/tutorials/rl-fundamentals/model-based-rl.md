---
title: "Model-Based RL"
description: "Learning how the environment works and using it to plan or practice: Dyna, model predictive control, ensembles, tree search and world models."
sidebar:
  order: 14
  label: "Model-Based RL"
lastUpdated: 2026-12-31
---

People try things in their heads before doing them. For example, you can tell that a stack of boxes will fall without toppling it. Every method since chapter 5 has given that up and learned only from what really happened, which is a big part of why they need so much experience.

Model-based methods learn to predict the environment and then use the predictions. A good model lets the agent practice without acting and adapt when the goal changes, since the physics stays the same.

## Learning a model

A **dynamics model** predicts what happens next. Given a state and an action, it outputs the next state and often the reward. Learning it is supervised learning on transitions, and every transition the agent ever sees is a valid example no matter which policy produced it.

$$
\min_\psi\; \mathbb{E}\big[\,\| f_\psi(s, a) - (s' - s) \|^2\,\big]
$$

Predicting the change in state, $s' - s$, usually works better than predicting $s'$ itself. Most things barely move in one step, and a network that outputs "no change" would already look accurate. If the environment is random, the model can output a mean and a spread.

With a model in hand there are two main ways to use it. We can generate extra experience for a model-free learner, or we can plan with it at the moment of decision.

## Dyna

Real steps are slow to collect, and a model can fill the time between them with practice. **Dyna** mixes real and imagined experience. After each real step, the agent updates its values as usual, updates its model, and then performs several more updates on transitions that the model makes up, starting from states it has seen before.

![Dyna with different amounts of imagined practice](/images/rl-fundamentals/19m-dyna.png)

These are averages over 20 runs of Q-learning in a maze with a reward only at the goal. In the second episode the plain version needs 690 steps, since a single success has taught it only about the last step before the goal. With 50 imagined updates per real step, it needs 42. The one success has already spread through most of the maze. The plot starts at the second episode, because in the first one no version has seen a reward yet.

The maze never changes, so the model is exactly right after seeing each move once. That's the best case, and the extra practice still costs about 50 times the computation per step.

## Planning with a model

A model can also be used directly, without learning a policy at all. At each step the agent imagines several sequences of actions, predicts where each one leads, and picks the one with the best total. The simplest planner, **random shooting**, tries random sequences. The **cross-entropy method** does this in rounds. It keeps the best few sequences, draws new ones near them, and repeats.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/model-based-rl/#planning-with-a-model" data-from="Executing the whole plan" data-to="it doesn&#x27;t have time to grow.">Why plan many steps ahead and then use only the first action?</p>
</aside>

Executing the whole plan would trust the model too far. Instead the agent takes only the first action, looks at where it really ended up, and plans again. This is **model predictive control**, or MPC. Each new look at the real state wipes out the prediction error so far, so it doesn't have time to grow.

### Practice: Three imagined plans

Our model says that the position changes by exactly the action taken. We start at 0, want to be at 3, and pay the distance from 3 after every step. Actions can be at most 2 in either direction.

<details class="cm-steps not-content" data-walkthrough="three-imagined-plans">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Choosing and replanning</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How a planner compares imagined futures and corrects itself.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The plan (1, 1, 1) visits 1, 2 and 3, so it costs 2 + 1 + 0 = 3.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The plan (2, 2, −1) visits 2, 4 and 3, so it costs 1 + 1 + 0 = 2.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The plan (2, 1, 0) visits 2, 3 and 3, so it costs 1 + 0 + 0 = 1. It wins, and the agent takes its first action, 2.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The floor is slippery and the agent lands at 1.5. Following the old plan would end at 2.5. Planning again from 1.5 chooses 1.5 as the next action.</div></li>
</ol>
</details>

The cross-entropy method takes only a few lines. This example has no limit on the action and uses the squared distance as the cost, so the best first action is 3.

```python
import numpy as np

def plan(model, cost, state, horizon=5, samples=500, elites=50, rounds=5, seed=0):
    rng = np.random.default_rng(seed)
    mean, std = np.zeros(horizon), np.full(horizon, 2.0)
    for _ in range(rounds):
        actions = rng.normal(mean, std, (samples, horizon))
        s, total = np.full(samples, state, float), np.zeros(samples)
        for t in range(horizon):
            s = model(s, actions[:, t])
            total += cost(s)
        best = actions[total.argsort()[:elites]]
        mean, std = best.mean(axis=0), best.std(axis=0)
    return mean

actions = plan(lambda s, a: s + a, lambda s: (s - 3) ** 2, state=0.0)
print(abs(actions[0] - 3) < 0.3)   # True
```

## Model errors

A model that is nearly perfect for one step can be far off after fifty. Each prediction becomes the input for the next one, so small errors feed on themselves, much like the [compounding errors](/tutorials/rl-fundamentals/imitation-learning/#compounding-errors) of a cloned policy.

We learned a model of the pendulum from about 2,400 steps of experience and compared its predictions with the real simulator.

![A learned model of the pendulum](/images/rl-fundamentals/19m-planning-with-a-learned-model.png)

After one step the predicted angle is off by 0.1 degrees on average. After ten steps it's 1.2 degrees, and after forty it's nearly 11. Planning 20 steps ahead stays in the range where the model can be trusted. These errors are for the model at the end of training. Earlier ones were rougher, and replanning at every step made up for it.

Used this way, the model pays off. After 200 steps of random data, the planner averaged $-253$ in its next episode and about $-146$ in the one after that. [SAC](/tutorials/rl-fundamentals/continuous-control/#soft-actor-critic) took about 3,500 steps to get above $-250$ on the same task, and the planner was there within 600. The planner does far more computing per step, since it imagines hundreds of action sequences every time it acts. We did give the planner the formula for the reward, and the pendulum's state is just three numbers. Both make the model's job much easier than it would be for a robot with a camera.

## Model uncertainty

Planners look for the best imagined outcome, and the best imagined outcome is often a mistake. For example, if the model wrongly believes that one strange action leads straight to the goal, the planner will find it. This is the same exploitation that [actors inflict on critics](/tutorials/rl-fundamentals/continuous-control/#twin-critics).

It helps if the model can tell where it's ignorant. A common method trains an **ensemble**, several models that differ in their random starting weights and the batches they see. They agree where there was data and disagree where there wasn't. A planner that averages over the ensemble, as in [PETS](https://arxiv.org/abs/1805.12114), is less impressed by a plan that only one member believes in. Some methods also subtract a penalty where the members disagree. The pendulum planner above used five models.

Keeping imagined episodes short helps as well. [MBPO](https://arxiv.org/abs/1906.08253) starts from real states in the replay buffer, imagines only a few steps from each, and trains SAC on the result. The short rollouts limit how far errors can build up, and starting from many real states still covers the long run.

## Tree search

In board games such as chess the rules are known, so the model is perfect and the difficulty is the number of possible futures. **Monte Carlo tree search** grows a tree of possible moves from the current position. To judge a new position, the original version plays the game out with quick, mostly random moves and sees who wins. Averaging many such results gives each move a value. The search explores promising branches more deeply, using a rule much like the [upper confidence bound](/tutorials/rl-fundamentals/multi-armed-bandits/#upper-confidence-bounds) from chapter 2 to decide where to look next.

[AlphaZero](https://arxiv.org/abs/1712.01815) combined this with learning. A policy network suggests which moves are worth considering, and a value network judges positions so the search needn't play to the end. The search produces better moves than the networks would alone, and the networks are then trained to match the search. Each makes the other stronger, in a loop that started from random play and reached superhuman chess, shogi and Go. Its successor MuZero learned the model too.

## World models

Predicting every pixel of the next camera image is hard and mostly unnecessary, because details such as the pattern of the carpet don't affect whether the robot reaches the door. **World models** compress observations into a small internal state and learn to predict how that state changes. A common way to train the compression is to ask the internal state to rebuild the current image and predict the reward. Looking ahead then happens entirely in the small state, with no future images to draw.

The agent can then practice inside the learned model. The Dreamer methods train an actor and a critic entirely on imagined sequences of internal states, and [DreamerV3](https://arxiv.org/abs/2301.04104) used one set of settings across many quite different domains.

What to keep in the internal state is still an open question. A model trained to reconstruct images may spend its capacity on details that don't matter and miss a small object that does.

## When a model helps

A model is most valuable when real steps are expensive, the dynamics are simple enough to learn, and the goal changes from time to time. It also gives you something to inspect, since you can look at what the agent expected to happen.

Model-free methods tend to win when experience is cheap or when the world is harder to predict than the task is to do. Catching a ball, for example, takes one simple reaction, and modeling the air flow around it would be a waste of effort. In the long run, model-based agents can also end up a little worse, limited by whatever their model can't capture.

## Key takeaways

- A dynamics model is trained by supervised learning and can use every transition, whoever collected it.
- Dyna uses the model for extra practice. MPC uses it to plan and replans at every step.
- Prediction errors compound over long horizons, and planners seek out exactly the errors that look good. Short rollouts and ensembles limit the damage.
- Tree search looks ahead selectively. Learned policies and values make it far more efficient, and it can also run on a learned model.
- Models save experience when the dynamics are easier to learn than the behavior.

All of this assumed that somebody gave the agent a reward, and writing one down is harder than it sounds.
