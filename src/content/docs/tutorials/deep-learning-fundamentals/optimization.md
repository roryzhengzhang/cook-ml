---
title: "Optimization"
description: "How networks are trained: loss landscapes, gradient noise, momentum, Adam and AdamW, learning rate schedules, batch size and clipping."
sidebar:
  order: 3
  label: "Optimization"
lastUpdated: 2026-12-31
---

Training a deep network is a search through millions of dimensions using only local information. At each step we know which way is downhill from where we stand, measured on a small batch of examples, and nothing about what lies further off.

That this works at all is a bit surprising. Whether it works well depends on a handful of choices, and the learning rate is usually the most important of them. [Machine Learning Fundamentals](/tutorials/machine-learning-basics/neural-networks/#the-training-loop) introduced momentum and Adam. This chapter looks at the difficulties they were designed for, and at schedules and batch sizes, which decide how a long run ends.

## Loss landscapes

It helps to know what kind of terrain we're on before picking a vehicle. For linear regression the loss is a bowl with one lowest point. A network's loss has no such guarantee. Swapping two hidden units along with their weights gives a different point with exactly the same loss, so there are always many equally good solutions.

People used to worry about getting trapped in bad **local minima**, places where every direction goes up. In very high dimensions these seem to be less of a problem than you'd think. For a point to be a minimum, the loss has to curve upward in every one of millions of directions. It's far more common for some directions to curve up and others down. Such a point is a **saddle**, and while the slope near it is small and progress is slow, there's a way out.

Two other features cause more trouble day to day. Plateaus have almost no slope, often because units have saturated or died. Narrow valleys are steep across and nearly flat along the bottom, and they deserve a closer look.

## Narrow valleys and momentum

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/optimization/#narrow-valleys-and-momentum" data-from="The steepest direction sets a limit" data-to="barely moves.">Why does one steep direction slow down progress in all the others?</p>
</aside>

When the loss curves much more sharply in one direction than in another, a single learning rate can't suit both. The steepest direction sets a limit, because too large a step there overshoots and diverges. A step small enough for that direction is so timid in the flat one that it barely moves.

For example, take the loss $\frac{1}{2}(w_1^2 + 30 w_2^2)$, which is 30 times as curved along $w_2$. Gradient descent diverges here once the learning rate passes $2/30 \approx 0.067$.

![Three optimizers in a valley](/images/deep-learning-fundamentals/20c-optimizer-paths.png)

With a learning rate of 0.06, plain gradient descent zigzags across the valley and is still well short of the bottom after 30 steps, with a loss of 0.99. **Momentum** keeps a running velocity. The sideways pushes alternate in sign and cancel, while the small pushes along the valley add up. It reaches 0.1 in the same number of steps and keeps its lead. Adam takes a smoother route, and on this particular valley it ends up about even with plain gradient descent. We picked reasonable settings for each method by hand, so the exact numbers shouldn't be read as a ranking.

Momentum needs a coefficient, usually 0.9. A steady slope then builds up to ten times its size, since $1 + 0.9 + 0.9^2 + \dots = 10$. That's why switching momentum on usually calls for a smaller learning rate.

## Adaptive learning rates

Different parts of a network can have gradients of very different sizes. The weights of a rarely used feature might get a real signal once in a hundred batches, and with one shared learning rate they hardly learn.

**RMSProp** keeps a running average of each weight's squared gradient and divides by its square root. Weights with large gradients take smaller steps and weights with small ones take larger steps. **Adam** adds momentum on top. Writing $g$ for the gradient, it keeps two averages

$$
m \leftarrow \beta_1 m + (1 - \beta_1) g \qquad s \leftarrow \beta_2 s + (1 - \beta_2) g^2
$$

and then moves by

$$
w \leftarrow w - \eta \, \frac{\hat{m}}{\sqrt{\hat{s}} + \epsilon}
$$

where the hats mean that each average is divided by $1 - \beta^t$ at step $t$. Both averages start at zero, so without that correction they'd be far too small early on. Typical values are $\beta_1 = 0.9$ and $\beta_2 = 0.999$.

If the gradient is steady, the ratio is close to 1 whatever its size, and each weight moves by about $\eta$. That makes Adam's learning rate easier to guess. Values around 0.001 or a little lower work for many networks, while a good rate for plain gradient descent can be anywhere.

**AdamW** fixes how weight decay is applied. If you add a squared penalty to the loss, its gradient gets divided by $\sqrt{\hat{s}}$ like everything else, so weights with large gradients are barely decayed. [AdamW](https://arxiv.org/abs/1711.05101) shrinks every weight by the same fraction in a separate step. It's the usual choice for transformers. For convolutional networks, plain gradient descent with momentum remains a strong option.

<details class="cm-collapse" id="muon-and-other-recent-optimizers">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Muon and other recent optimizers</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Adam treats each weight separately. Newer methods look at a whole weight matrix at once. **Muon** takes the momentum matrix and replaces it with a nearby matrix whose singular values are all about equal, so an update can't be dominated by one or two directions. It has been used to train several large language models, usually with Adam still handling embeddings and other parameters that aren't matrices. [Warmup and Muon](/tutorials/llm-deep-dive/numerics-and-training-stability/#warmup-and-muon) in LLM Deep Dive covers it in more detail.

Second-order methods go further and estimate the curvature of the loss. A full table of curvatures has one entry for every pair of weights, which is hopeless for a large network, so these methods rely on compact approximations.

</details>

## Gradient noise and batch size

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/optimization/#gradient-noise-and-batch-size" data-from="The error shrinks with the square root" data-to="only halves the noise.">How much does a batch four times as large reduce gradient noise?</p>
</aside>

Using the full training set for every step would be accurate and hopelessly slow. A mini-batch gives an estimate of the true gradient, and it pays to know how rough that estimate is.

We took an untrained network on 1,400 digits and compared batch gradients with the full one. The table gives the typical size of the error divided by the size of the true gradient.

| Batch size | 1 | 4 | 16 | 64 | 256 |
| --- | --- | --- | --- | --- | --- |
| Relative error | 8.7 | 4.3 | 2.2 | 1.1 | 0.5 |

At a batch of 16 the noise is twice as large as the signal, and training works anyway, because the errors of successive steps point in random directions and mostly average out. The error shrinks with the square root of the batch size, so four times the work only halves the noise.

That makes very large batches inefficient per example. They're still attractive, because a GPU processes 256 images in hardly more time than 16. In practice people use the largest batch that fits comfortably and raise the learning rate to match. For plain gradient descent, a common rule is to scale the rate in proportion to the batch size. It was used to [train ImageNet in an hour](https://arxiv.org/abs/1706.02677), and it breaks down past some size that depends on the problem.

There's also some evidence that the noise in small batches steers training toward solutions that generalize better. The effect is real in some experiments and disappears in others once the learning rate is tuned for each batch size, so treat it as a minor consideration.

## Learning rate schedules

Early in training you want big steps, because there's a long way to go. Near the end, those same big steps keep the weights bouncing around the bottom. No constant rate is right for both.

![Schedules and their effect](/images/deep-learning-fundamentals/20c-learning-rate-schedules.png)

To see the effect, we trained a linear classifier on digits with a tenth of the labels scrambled, which keeps the gradients noisy to the end. A constant rate of 1.0 drops fast and then hovers at a loss of 0.68. A constant rate of 0.05 is smooth and slow, and only gets to 0.79 in the same number of steps. Starting at 1.0 and following a cosine curve down to zero gives 0.63. Until about halfway it's indistinguishable from the large constant rate, and then it settles lower.

A few shapes are common. **Step decay** divides the rate by ten at chosen points. **Cosine decay** lowers it smoothly and has one fewer thing to tune. Both need you to decide the length of the run in advance.

**Warmup** does the opposite at the very start and raises the rate from near zero over the first few hundred or thousand steps. Fresh random weights often give large, unreliable gradients, and Adam's averages are based on only a few batches, so full-size steps can do lasting damage. Transformers are particularly sensitive to this.

## Gradient clipping

Now and then a batch produces a gradient many times larger than usual. One such step can undo hours of training. **Gradient clipping** compares the length of the whole gradient with a limit $c$ and rescales it if it's too long:

$$
g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)
$$

The direction stays the same and only the step length changes. A limit of 1.0 is a common starting point. It's standard for recurrent networks and transformers.

It's worth logging the gradient's length before clipping. If nearly every step gets clipped, the limit is acting as your real learning rate. If the length creeps up over a run, something is going unstable and clipping is hiding it.

## Choosing settings

Most of the benefit comes from one number. Try learning rates a factor of three apart, such as 0.0003, 0.001 and 0.003, for short runs, and take the largest that trains smoothly. Then add a schedule. Tune weight decay after that. The momentum coefficients rarely need touching.

When you compare optimizers, tune the learning rate for each one separately. Plenty of claimed improvements vanish when the baseline gets the same care.

## Key takeaways

- In high dimensions, saddles, plateaus and narrow valleys get in the way more often than bad local minima do.
- Momentum cancels back-and-forth movement and builds speed along steady directions.
- Adam gives each weight its own step size, and AdamW keeps weight decay separate from that scaling.
- Mini-batch noise falls with the square root of the batch size, so larger batches have diminishing returns per example.
- Start with large steps and finish with small ones. Cosine decay with a short warmup is a good default.
- Tune the learning rate before anything else, and tune it again for each method you compare.

A good optimizer still can't help if the gradient is zero or infinite by the time it reaches the first layer. Keeping it in a sensible range is the job of initialization and normalization.
