---
title: "Deep Networks"
description: "Why networks are built from many layers: folding, reuse, learned representations, and the gap between what a network can represent and what it learns."
sidebar:
  order: 1
  label: "Deep Networks"
lastUpdated: 2026-12-31
---

A network with one hidden layer can already approximate almost any function you care about, if you make it wide enough. So it's fair to ask why anyone stacks ten, fifty or a hundred layers on top of each other, especially since deep networks are harder to train.

The short answer is that depth lets a network reuse its own work. What one layer computes becomes raw material for all the layers after it, and some patterns take far fewer units to describe that way. The features also get more useful along the way, which turns out to matter well beyond the task the network was trained on.

This chapter picks up where [Neural Networks](/tutorials/machine-learning-basics/neural-networks/) in Machine Learning Fundamentals leaves off. It assumes the forward pass, [backpropagation](/tutorials/machine-learning-basics/neural-networks/#backpropagation) and the [training loop](/tutorials/machine-learning-basics/neural-networks/#the-training-loop) from there, and looks at what the extra layers buy.

## Piecewise linear functions

To compare deep and shallow networks, we need a way to measure how complicated a function they can draw. ReLU networks make that easy, because everything they compute is built from straight pieces.

A ReLU unit is flat on one side of some point and a straight slope on the other. Add up several of them and you get a line that bends wherever one of the units switches on or off. Between bends the function is perfectly straight. So with one input and one hidden layer of $n$ units, the output has at most $n$ bends, which gives $n + 1$ straight pieces. To draw something with a thousand bends you need a thousand units.

With more inputs the pieces become flat regions separated by creases, but the idea carries over. The number of pieces is a rough measure of how much detail a network can express.

## Folding

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/deep-networks/#folding" data-from="Each new layer runs the whole earlier picture" data-to="doubles the number of pieces.">How can adding two units double the number of straight pieces?</p>
</aside>

Adding units to a layer adds bends one at a time. Adding a layer can multiply them, and the reason is easiest to see with a tiny layer that folds the number line in half.

Take two ReLU units and combine them as

$$
f(x) = 2\max(0, x) - 4\max(0, x - 0.5)
$$

On the interval from 0 to 1, this climbs from 0 to 1 and comes back down. The points 0.3 and 0.7 both land on 0.6, so whatever the next layer does to one of them, it does to the other. The input has been folded at the middle.

Now feed the output into the same layer again. Each new layer runs the whole earlier picture once on the way up and once more on the way down, so it doubles the number of pieces.

![One small layer applied repeatedly](/images/deep-learning-fundamentals/20a-folding-with-depth.png)

Four layers use 8 hidden units in total and draw 16 pieces. One hidden layer would need 15 units for that. The gap widens quickly. Ten layers would use 20 units for 1,024 pieces, where a single layer needs 1,023 units. [Telgarsky](https://arxiv.org/abs/1602.04485) turned this folding picture into a proof that some deep networks can't be matched by shallow ones of any reasonable size.

The catch is in the word "some". Folding pays off when the target has structure that repeats, so that one piece of work can be used in many places. A function with a thousand unrelated bends needs about a thousand numbers to describe, and no arrangement of layers gets around that.

## Representable and learnable

Showing that good weights exist says nothing about whether gradient descent will find them. The two questions get mixed up all the time, and a small experiment pulls them apart.

We built a target by folding the line three times, which gives a zigzag with 8 pieces. This is exactly the kind of function depth is good at. Then we trained two networks with about the same number of parameters to copy it. The shallow one had 96 units in one layer, and the deep one had three layers of 11. Each got ten random starts.

| Network | Parameters | Runs with error below 0.001 |
| --- | --- | --- |
| 1 hidden layer of 96 | 289 | 10 of 10 |
| 3 hidden layers of 11 | 298 | 2 of 10 |

The shallow network won easily. In theory three layers of two units would do, but eight of the ten deep runs got stuck on a poor copy. Narrow deep networks are hard to train, because a unit that dies or points the wrong way in an early layer spoils everything after it.

So depth is an opportunity that training has to make use of. Most of the next few chapters are about the tricks that let it. Good optimizers, careful starting weights, normalization and shortcut connections are what turned very deep networks from a theoretical curiosity into the normal choice. Width helps as well. Real networks are both deep and far wider than they'd need to be, and the spare units give gradient descent more ways to succeed.

## Learned representations

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/deep-networks/#learned-representations" data-from="we measured how much of the spread" data-to="down to 22%.">How can you tell that later layers group the digits better?</p>
</aside>

The more practical case for depth is about features. A linear classifier can only split its inputs with flat boundaries, so it helps if examples of the same class already sit close together. Raw inputs rarely do. Two photos of the same cat can differ in nearly every pixel.

Each hidden layer is a new description of the input, usually called a **representation**. Training pushes the last one toward something a linear classifier can handle, because the output layer is exactly that. The earlier ones get pulled along, since they have to supply what the later ones need.

We trained a network with three hidden layers of 64 units on 1,200 of the small handwritten digits used in Machine Learning Fundamentals. For the remaining 597 digits, we measured how much of the spread between images comes from differences within the same class. In the raw pixels it's 58%. After the first hidden layer it's 34%, and after the third it's down to 22%.

![Digits in three representations](/images/deep-learning-fundamentals/20a-representations-by-layer.png)

A flat picture can only show part of what goes on in 64 dimensions, so the classes still overlap here more than they do in the network. Simply assigning each digit to the nearest class average gets 90% right on raw pixels and 96% on the last hidden layer, which is a fairer summary.

In image networks the layers often line up with a rough hierarchy, with edges first, then textures and parts, then objects. It's a useful picture and it has been observed many times. Nothing forces a network to organize itself that way, though, and individual units often respond to odd mixtures of things.

The same property makes deep networks reusable. A representation learned on one large dataset often works for a related task with little data, which is the subject of [transfer learning](/tutorials/deep-learning-fundamentals/transfer-learning/).

## The return of neural networks

Most of these ideas are old. Backpropagation was popular in the 1980s, and convolutional networks were reading checks in the 1990s. Deep learning took off around 2012, when [AlexNet](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) won the ImageNet competition by a wide margin. What changed was mostly the surroundings.

- **Data.** ImageNet offered 1.2 million labeled images. A deep network trained on a few thousand would have lost to simpler methods.
- **Hardware.** Graphics cards do large matrix multiplications quickly, and that's nearly all a network needs.
- **Training methods.** ReLU, better initialization, dropout and later normalization made deep stacks trainable.
- **Software.** Libraries that compute gradients automatically meant that a new architecture took an afternoon to try.

More data and more compute have kept helping since then, and performance often improves along surprisingly smooth curves as both grow. [Compute optimal scaling](/tutorials/llm-fundamentals/pretraining-at-scale/#compute-optimal-scaling) in LLM Fundamentals looks at those curves for language models.

## When depth isn't worth it

It's easy to come away thinking that deep learning should be the default. On tables of customer records or sensor readings with a few thousand rows, [boosted trees](/tutorials/machine-learning-basics/trees-and-ensembles/#gradient-boosting) are usually as good or better, train in seconds and need less care.

Deep networks earn their cost when the input is raw and high-dimensional, as with pixels, sound, text or molecules, and when there's a lot of data or a pretrained model to start from. They're a poor fit when you need to explain each prediction exactly, or when a linear model is already close to the noise in the labels. Trying a simple baseline first costs little and tells you how much there is to gain.

## Key takeaways

- A ReLU network computes a function made of flat pieces. Extra units in a layer add pieces, and extra layers can multiply them.
- Depth saves units when the target has structure that can be reused. It doesn't help with patterns that have nothing in common.
- Being able to represent a function is different from learning it. In our test, narrow deep networks failed 8 times out of 10 on a target that suited them in theory.
- Hidden layers turn raw inputs into representations in which the classes are easier to separate.
- Data, hardware, training methods and software all had to improve before deep networks took over.

Training a deep network means finding a slope for every weight in it, through whatever mix of operations it happens to contain. The next chapter shows how software does that without anyone deriving a formula.
