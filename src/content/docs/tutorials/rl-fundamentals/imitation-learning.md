---
title: "Imitation Learning"
description: "Learning from demonstrations: behavior cloning, compounding errors, DAgger, conflicting demonstrations, expressive policies and action chunking."
sidebar:
  order: 12
  label: "Imitation Learning"
lastUpdated: 2026-12-31
---

Trial and error is a slow way to learn something that other people already do well. For example, nobody learns to drive by trying random steering angles and being told at the end of the trip how it went. For many tasks it's also unsafe, and for others nobody can write down a reward at all.

If we have recordings of someone doing the task, we can try to copy them. Imitation learning turns a decision problem back into something close to supervised learning. That makes it simple and stable, and most robot learning today starts this way.

## Behavior cloning

Demonstrations come as pairs of what the expert saw and what the expert did. **Behavior cloning** trains a policy to predict the action from the state, with the recorded actions as labels.

$$
\min_\theta\; \mathbb{E}_{(s, a) \sim \text{demos}}\big[-\log \pi_\theta(a \mid s)\big]
$$

There is no reward, no value function and no exploration. With a bell-shaped policy of fixed width, this loss amounts to squared error between the predicted and recorded actions. Training is a few lines of ordinary supervised code, and a pretrained vision model can supply the features.

It's the right thing to try first when good demonstrations are available. If it works, the problem is solved with far less trouble than any method in the earlier chapters.

## Compounding errors

Supervised learning assumes that test data looks like training data. A cloned policy breaks that assumption by acting. A small mistake takes it to a state slightly unlike anything in the demonstrations, where its predictions are a little worse, so the next mistake is larger. In driving, for example, the expert stays near the center of the lane, so the recordings contain almost nothing about getting back to it.

Suppose a policy has a 1% chance of a mistake at each step, and a single mistake puts it somewhere it can't recover from. The chance of getting through 100 steps is $0.99^{100}$, or about 37%. On a test set of expert states, the same policy would score 99%.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/imitation-learning/#compounding-errors" data-from="If errors were independent" data-to="the square of the episode length.">Why do a cloned policy&#x27;s mistakes grow faster than the length of the task?</p>
</aside>

If errors were independent and harmless, their number would grow in proportion to the length of the episode. Here an early mistake can spoil every step after it, and the total cost can grow with the square of the episode length. This gap between the states in the data and the states the policy visits is called **distribution shift**, and it's the central difficulty of learning from someone else's experience.

## DAgger

The expert's recordings lack the states that the learner gets itself into. So let the learner drive, and ask the expert what should have been done. This is the idea behind [DAgger](https://arxiv.org/abs/1011.0686), short for dataset aggregation.

1. Train a policy on the demonstrations.
2. Run that policy and record the states it visits.
3. Have the expert label those states with the correct actions.
4. Add them to the dataset, retrain, and repeat.

After a few rounds the dataset covers the learner's own typical mistakes and how to recover from them. When the expert can recover from the learner's mistakes, the number of errors then grows only in proportion to the episode length.

We compared the two on a simulated car that gets pushed around by wind and has to stay on the road for 200 steps. Each round gave each method at most 40 new expert labels, and the labels were noisy, as if given by an unsteady hand. The lines are averages over 16 repetitions, and the bands show one standard error.

![DAgger and behavior cloning with equal labels](/images/rl-fundamentals/19k-dagger-and-behavior-cloning.png)

With 40 labels both versions are the same policy, and it completes about 27% of its drives. At 240 labels DAgger completes 99% and behavior cloning 52%. Cloning struggles here because the labels are noisy. Near the center of the road, where the expert always drives, the correct steering is so small that a noisy label says very little about it. DAgger's labels come from further out, where the right correction is large enough to stand out.

With perfectly clean labels this road is easy enough that plain cloning also completes every drive. On harder tasks, clean recordings can still lack the recovery states, and DAgger helps there too.

It's awkward for a person, though, to say what steering angle they would have used in a situation they're only watching. A common alternative lets the human take over when things start to go wrong and records only those corrections. Another is to add noise while the expert demonstrates, so the recordings include some recoveries.

## Conflicting demonstrations

People solve the same situation in different ways. For example, with a tree straight ahead, some drivers go left and others go right. Both are fine, and the average of the two goes into the tree.

A policy trained with squared error predicts exactly that average. A bell-shaped policy has the same problem, since its peak sits at the mean.

![Two action models fitted to conflicting demonstrations](/images/rl-fundamentals/19k-conflicting-demonstrations.png)

In this made-up dataset no demonstration steers into the tree. The fitted bell curve does so 31% of the time. The network isn't too small, and more data wouldn't help. The output simply can't represent two separate choices. A mixture of two bell curves handles it.

Before adding layers or collecting more recordings, it's worth checking whether the policy can express what the demonstrators did.

## Expressive policies

With one steering angle a mixture is enough. A robot with two arms, for example, may have 14 numbers to output, seven for each arm, and good combinations of them are scattered through that space in complicated ways. Several kinds of model can capture this.

- **Discretized actions** split each dimension into bins and predict them one after another, each depending on the ones before. This is how language models produce text, and large vision-language-action models have used it for robots.
- **Diffusion policies** start from random noise and refine it into an action over several denoising steps. They represent complicated distributions well, as [Diffusion Policy](https://arxiv.org/abs/2303.04137) showed on robot manipulation.
- **Flow matching** is closely related. It learns which direction to move a noisy sample at each moment so that it ends up at a realistic action, and it often needs fewer steps.

They cost more computation per decision, which matters when a robot has to react many times per second.

## Action chunking

Predicting one action at a time gives a policy many chances to drift, and many chances to change its mind. A policy that picks left on one step and right on the next has the same trouble with the tree as the average does.

With **action chunking**, the policy predicts a short sequence, perhaps the next half second of motion, and executes all or part of it before looking again. Fewer decisions mean fewer places for errors to compound, and each chunk commits to one way of doing things. Human demonstrations also contain pauses and hesitations that are hard to explain from a single frame, and chunks smooth over them. The approach became popular with [low-cost two-armed robots](https://arxiv.org/abs/2304.13705).

While it executes a chunk, the robot isn't responding to what it sees. Long chunks make it slow to react, so the length has to fit the task.

## Limits of imitation

Copying can't easily exceed the person being copied. A cloned policy doesn't know what the task is for, so it has no way to tell an expert's good habits from the bad ones, and it reproduces both. Performing better than the demonstrations takes some notion of success.

Another trap is that a policy can latch onto the wrong cue. For example, if the dashboard light comes on whenever the driver brakes, a policy that sees the light can learn "brake when the light is on". It predicts the recordings almost perfectly and never starts braking by itself. This is called **causal confusion**, and giving the policy more inputs can make it worse.

Imitation and RL fit together well. A common recipe clones demonstrations first and then improves the result with reward. The cloned policy already finds some reward, so RL doesn't have to start from random behavior that may never find any. Language models follow the same pattern, with [supervised fine-tuning](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#supervised-fine-tuning) before RL.

## Key takeaways

- Behavior cloning is supervised learning on recorded states and actions. It needs no reward and is a good first attempt.
- Small errors lead to unfamiliar states, where errors get larger. High accuracy on expert data doesn't guarantee good behavior.
- DAgger collects expert labels in the states the learner actually reaches, which are the ones where it needs them.
- When demonstrators disagree, averaging their actions can be worse than any of them. The policy needs an output that can represent several choices.
- Action chunks reduce drift and indecision, and they slow down reactions.
- Imitation alone rarely beats the demonstrator.

Demonstrations are one kind of recorded data. The next chapter looks at recordings of mixed quality that come with rewards attached.
