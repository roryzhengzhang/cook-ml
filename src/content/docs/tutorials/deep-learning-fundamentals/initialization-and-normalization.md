---
title: "Initialization and Normalization"
description: "Keeping signals in range in deep networks with careful starting weights, batch and layer normalization, and residual connections."
sidebar:
  order: 4
  label: "Init and Normalization"
lastUpdated: 2026-12-31
---

Every layer multiplies what it receives. If each one shrinks the signal by a tenth, thirty layers leave about 4% of it. If each one enlarges it by a tenth, thirty layers make it 17 times bigger. The same happens to gradients on the way back, and a network in either state won't learn.

For a long time this kept networks shallow. Three ideas changed that. Starting weights can be scaled so that signals keep their size. Normalization layers can correct the size as training goes on. And shortcuts can give the gradient a path that skips the multiplying. Nearly every modern network uses all three.

## Signal size

The goal at the start of training is modest. A hidden value should be about as large in layer 30 as in layer 1.

A unit adds up $n_{\text{in}}$ products. If the weights are random with mean zero and variance $v$, the variance of the sum is $n_{\text{in}} v$ times the typical squared input. Choosing $v = 1/n_{\text{in}}$ keeps the size steady through a linear layer. ReLU throws away about half of it, so there the right choice is $v = 2/n_{\text{in}}$, which is the [He initialization](/tutorials/machine-learning-basics/neural-networks/#stable-training) from Machine Learning Fundamentals.

![Signal size through 30 layers](/images/deep-learning-fundamentals/20d-signal-size-by-layer.png)

With ReLU, the difference between a variance of $1/n_{\text{in}}$ and $2/n_{\text{in}}$ looks small on paper. After 30 layers it's the difference between hidden values around 0.00002 and around 0.7. A variance of $3/n_{\text{in}}$ overshoots, and the values reach about 290.

Tanh is more forgiving on the high side. It can't output anything beyond 1, so large weights don't make the signal explode. They push the units into the flat ends of the curve, where the slope is close to zero, and the gradient suffers instead.

The backward pass wants the same thing with the number of outputs in place of inputs. **Xavier initialization** splits the difference and uses a variance of $2/(n_{\text{in}} + n_{\text{out}})$. It was designed for tanh-like units. Libraries pick something reasonable by default, so you mostly need to think about this when you write a custom layer or stack layers very deep.

## Batch normalization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/initialization-and-normalization/#batch-normalization" data-from="During training it uses the mean" data-to="averages collected during training.">Why does batch norm behave differently during training and prediction?</p>
</aside>

Good starting weights only help at the start. As soon as they change, the sizes drift, and each layer has to keep adjusting to what the previous ones now send it.

**Batch normalization** fixes the scale inside the network, at every step. For each feature, it takes the values across the examples in the batch, subtracts their mean $\mu$, divides by their standard deviation $\sigma$, and then applies a learned scale and shift:

$$
\hat{z} = \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} \qquad \text{output} = \gamma \hat{z} + \beta
$$

The learned $\gamma$ and $\beta$ let the network choose a different scale when that's useful. What they buy is a scale controlled by two parameters, where before it depended on every weight in the layers below.

When it was [introduced in 2015](https://arxiv.org/abs/1502.03167), batch norm allowed learning rates many times larger and made training much less sensitive to initialization. Why it works so well is still debated. The original explanation was that it stops the inputs of each layer from shifting. [Later experiments](https://arxiv.org/abs/1805.11604) found that the shifting isn't the main issue, and that normalization makes the loss surface smoother, so each gradient stays accurate over a longer step.

It has an awkward side. During training it uses the mean and variance of the current batch, so an example's output depends on which other examples it was grouped with. At prediction time there may be no batch at all, and it switches to averages collected during training. Forgetting to make that switch is one of the most common bugs in deep learning code. Batches of only a few examples give noisy averages, and results get worse.

## Layer and group normalization

If depending on the batch is the problem, we can average over something else. The methods differ only in which values share a mean and a variance.

![Groups of values for three methods](/images/deep-learning-fundamentals/20d-normalization-groups.png)

**Layer normalization** uses all the features of a single example. It behaves identically in training and prediction and works with a batch of one. Sequence models depend on that, because their inputs vary in length. It's the standard in transformers, often in a cheaper form called [RMSNorm](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/#layer-normalization-and-rmsnorm) that skips subtracting the mean.

**Group normalization** sits between the two. It splits an example's channels into groups and normalizes each one. In convolutional networks it's a good replacement for batch norm when memory limits you to small batches, as it often does in detection and segmentation.

| Method | Averages over | Typical use |
| --- | --- | --- |
| Batch norm | the batch, for each channel | image classifiers with large batches |
| Layer norm | all features of one example | transformers, recurrent networks |
| Group norm | groups of channels in one example | vision with small batches |

In image networks, batch and group norm also average over all positions in the image, since a channel means the same thing everywhere.

## Residual connections

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/initialization-and-normalization/#residual-connections" data-from="a deeper network could copy" data-to="the extra layers do nothing.">Why should a deeper network never have a higher training loss in principle?</p>
</aside>

Even with good initialization and normalization, people found that very deep networks trained worse than moderately deep ones. The odd part was that the training loss itself went up, so overfitting couldn't be the cause. In principle a deeper network could copy the shallow one and have the extra layers do nothing. In practice gradient descent couldn't find even that.

The remedy is to make doing nothing easy. A **residual block** adds its input to its output:

$$
y = x + F(x)
$$

Here $F$ is a couple of ordinary layers. If $F$ outputs zero, the block passes $x$ along untouched. So each block starts from "change nothing" and learns a correction.

The gradient benefits too. The slope of $y$ with respect to $x$ is $1 + F'(x)$, and that 1 is always there. In a plain stack the gradient is a long product that can vanish. With shortcuts, one term in the result has passed through no weights at all, so the early layers always hear something from the loss.

We trained plain and residual networks on 1,200 digits for 600 steps, tried five learning rates for each, and kept the best by training loss.

![Depth with and without shortcuts](/images/deep-learning-fundamentals/20d-depth-with-and-without-shortcuts.png)

| Network | 4 weight layers | 50 weight layers |
| --- | --- | --- |
| Plain | 98% | 26% |
| Plain with layer norm | 99% | 11% |
| Residual | 98% | 98% |
| Residual with layer norm | 98% | 98% |

The numbers are accuracy on held-out digits, averaged over four runs. Without shortcuts, 50 layers hardly learn at all, and adding layer norm on its own didn't rescue them here. With shortcuts, they match the shallow network. They don't beat it, because this task is too easy to need the depth.

Shortcuts first appeared in [ResNet](https://arxiv.org/abs/1512.03385), which trained 152 layers on ImageNet in 2015. They're now everywhere, transformers included.

## Ordering the block

With a residual block you have to decide where the normalization goes, and the choice affects stability more than you'd guess.

The first transformers normalized after the addition, which is called **post-norm**. The original ResNet was similar, with a ReLU after every sum. Either way, something sits on the shortcut path in every block. **Pre-norm** moves the normalization inside $F$, at the front, and leaves the shortcut completely clear:

$$
y = x + F(\text{norm}(x))
$$

Pre-norm is easier to train at great depth and is the common choice in large models. Since nothing on the main path ever rescales the sum, one more normalization is usually placed after the last block.

```python
import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.layers = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return x + self.layers(self.norm(x))

x = torch.randn(8, 64)
net = nn.Sequential(*[ResidualBlock(64) for _ in range(100)])
print(torch.equal(net(x), x))   # True
```

Setting the last layer of each block to zero means that a fresh network of any depth passes its input straight through. It then grows more complicated as training goes on. Starting those weights small, without going all the way to zero, works for the same reason.

## Key takeaways

- Each layer scales its input, so small errors in scale compound quickly with depth.
- Initialize with a weight variance of $2/n_{\text{in}}$ for ReLU and about $1/n_{\text{in}}$ for tanh-like units.
- Batch norm uses batch statistics in training and stored averages at prediction time. Layer norm treats both the same.
- Residual connections let a block start out doing nothing and give the gradient a direct path. In our test they made 50 layers trainable where plain ones failed.
- Pre-norm keeps the shortcut path clear and is the safer choice for deep stacks.

Now that the network trains reliably, the danger moves to the other side. It may fit the training set far too well.
