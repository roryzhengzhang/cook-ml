---
title: "Automatic Differentiation"
description: "How deep learning libraries compute gradients: computational graphs, reverse mode, a small working engine, memory costs and gradient checks."
sidebar:
  order: 2
  label: "Autodiff"
lastUpdated: 2026-12-31
---

Working out gradients by hand is fine for two layers. Modern networks mix dozens of kinds of operations, and people change them daily. If every change meant a page of calculus and a hand-written backward pass, hardly anyone would experiment, and many of those who did would get a sign wrong.

Automatic differentiation removes that chore. You write ordinary code for the forward pass, and the library produces exact slopes for every parameter. It feels like magic the first time, yet the whole idea fits in about thirty lines of Python. Knowing what's in those lines also explains a lot of everyday behavior, such as why gradients pile up, why training runs out of memory, and what `detach` is for.

## Computational graphs

Any calculation, however long, is a chain of small steps like add, multiply and exponentiate. We know the slope of each of those, so the problem reduces to keeping track of how they connect.

A **computational graph** is that record. Each value is a node, and an arrow runs from each input to whatever was computed from it. Here's one for $c = ab$, $d = a + 1$ and $L = cd$, with $a = 2$ and $b = 3$.

![Slopes in a small graph](/images/deep-learning-fundamentals/20b-computational-graph.png)

Every arrow carries a **local slope**, which says how much the output of that step moves when one of its inputs moves. For a product, the slope with respect to one factor is the other factor. That's why the arrow from $a$ to $c$ carries 3.

To get the slope of $L$ for some node, multiply the local slopes along a path from that node to $L$. When there are several paths, add them up. Here $a$ reaches $L$ through both $c$ and $d$. The first path contributes $3 \times 3 = 9$ and the second $1 \times 6 = 6$, so the total is 15.

The adding matters in practice, because networks reuse values constantly. A filter applied at every position of an image or a weight used at every step of a sequence collects one contribution from each use.

## Forward and reverse mode

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/automatic-differentiation/#forward-and-reverse-mode" data-from="A network has millions of inputs" data-to="one backward sweep is enough.">Why do deep learning libraries sweep backward through the graph?</p>
</aside>

The chain rule doesn't care in which order you multiply, but the amount of work depends on it a great deal.

**Forward mode** starts from one input and pushes its slope through the graph to every output. One sweep answers the question "what does this input affect?" You need a separate sweep for every input. **Reverse mode** starts from one output and works back, so one sweep answers "what affects this output?" for all inputs at once.

A network has millions of inputs in this sense, since every weight counts, and it has a single output, the loss. With reverse mode, one backward sweep is enough. Forward mode would take one per weight. Backpropagation is reverse mode applied to a network.

The sweep never builds the full table of slopes between two layers. For a layer with 1,000 inputs and 1,000 outputs, that table would hold a million numbers per example. Instead, each operation takes the slopes arriving at its output and returns the slopes at its inputs. For a matrix product $Y = XW$, if $G$ holds the slopes at $Y$, then the slopes at $W$ and $X$ are

$$
X^\top G \qquad \text{and} \qquad G W^\top
$$

These have the same shapes as $W$ and $X$, and each costs about as much as the forward product. That's where the rule of thumb comes from that a backward pass takes roughly twice as long as a forward pass.

Forward mode still has its uses, for instance when a function has few inputs and many outputs, or when you need the slope in a single direction.

## A small engine

The mechanism is easier to trust once you've seen all of it. The class below stores a number, the values it came from, and a function that passes slopes back to them.

```python
import math

class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad, self.parents = data, 0.0, parents
        self.push = lambda: None          # how to send slopes to the parents

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        def push():
            self.grad += out.grad
            other.grad += out.grad
        out.push = push
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def push():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out.push = push
        return out

    def tanh(self):
        out = Value(math.tanh(self.data), (self,))
        def push():
            self.grad += (1 - out.data ** 2) * out.grad
        out.push = push
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):
            if v not in seen:
                seen.add(v)
                for p in v.parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):
            v.push()

a, b = Value(2.0), Value(3.0)
loss = (a * b) * (a + Value(1.0))
loss.backward()
print(loss.data, a.grad, b.grad)   # 18.0 15.0 6.0
```

The forward pass builds the graph as a side effect of doing arithmetic. `backward` then lists the nodes so that each one comes after everything it was computed from, and walks that list in reverse. By the time a node passes its slope on, it has already heard from everyone who used it.

Each `push` uses `+=`, which is the adding of paths from the figure. With a plain `=`, the second path into `a` would erase the first, and the answer would be 9 or 6.

PyTorch works the same way with arrays in place of single numbers and hundreds of operations in place of three. Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) is a slightly fuller version that can train a small network.

## Gradients in practice

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/automatic-differentiation/#gradients-in-practice" data-from="Calling backward adds to whatever" data-to="before each new batch.">Why does a PyTorch training loop call zero_grad?</p>
</aside>

Once you know the mechanism, several habits of deep learning code stop looking arbitrary.

Calling backward adds to whatever is already stored in `.grad`. The library can't tell whether you meant to combine two losses or forgot to clear the last one, so you clear the gradients yourself before each new batch. Some people use the adding on purpose. Run four batches of 16, then take one step, and you've trained with a batch of 64 using the memory of 16. This is called **gradient accumulation**, and the losses should be divided by four so the sum becomes an average.

Sometimes a value should count as a fixed number even though it was computed from the weights. `detach` cuts the arrow, so the value is kept and no slope flows back through it. The targets in [deep Q-learning](/tutorials/rl-fundamentals/deep-q-networks/#function-approximation) need this, and so does the generator's output while a [GAN](/tutorials/deep-learning-fundamentals/generative-adversarial-networks/) trains its discriminator.

When you only want predictions, `torch.no_grad()` skips recording the graph, which saves memory and some time.

Operations such as rounding, or picking the largest entry, have a slope of zero almost everywhere. Nothing useful comes back through them. People either replace them with a smooth version or pretend during the backward pass that the operation did nothing, which is known as the **straight-through estimator**. It's biased, and it often works anyway.

## Memory

Training a network needs far more memory than using it, and the reason is the graph. The slope for a weight depends on the value that came into it, so the values from the forward pass have to wait until the backward pass reaches them. These stored values are called **activations**. Their total grows with depth, batch size and input size, and for image networks they usually outweigh the parameters.

If memory runs out, the first thing to try is a smaller batch. Another option is to store less and compute some of it twice. **Checkpointing** keeps only every so many layers and recomputes the ones in between when the backward pass needs them.

Suppose a network has 64 layers, each with activations of the same size. Storing everything takes 64 units of memory. Split the layers into 8 blocks of 8 and keep only the input of each block. During the backward pass you recompute one block at a time, so you hold 8 block inputs plus the 8 layers of the current block. That's 16 units, a quarter of the original, at the price of about one extra forward pass. In general the saving is best with around $\sqrt{n}$ blocks for $n$ layers, as [Chen and colleagues](https://arxiv.org/abs/1604.06174) point out.

## Gradient checks

A custom backward pass can be wrong and still look plausible. The loss may even go down, only more slowly than it should. So it's worth testing it against a slope measured directly.

Nudge one input up and down by a small $h$ and compare the results:

$$
\frac{\partial L}{\partial w} \approx \frac{L(w + h) - L(w - h)}{2h}
$$

You might expect a smaller $h$ to always be better. It isn't, because computers round. Once $h$ gets tiny, the two losses agree in nearly all their digits, and the subtraction leaves mostly rounding error.

![Accuracy of a nudged slope](/images/deep-learning-fundamentals/20b-finite-difference-error.png)

This test used $e^x \sin x$ at $x = 1$. With 64-bit numbers, a nudge near $10^{-5}$ gets the slope right to about eleven digits. With the 32-bit numbers that networks normally use, the best you can hope for is about five, and by $10^{-7}$ the answer is off by a quarter. That's why gradient checks are run in 64-bit precision. PyTorch has one built in as `torch.autograd.gradcheck`.

## Key takeaways

- A computational graph records how each value was computed. Slopes multiply along a path and add across paths.
- Reverse mode gets the slope of one loss for every weight in a single backward sweep.
- Gradients accumulate in PyTorch, which is useful for large effective batches and a bug when you forget to clear them.
- Training memory goes mostly to stored activations. Checkpointing trades some extra compute for less memory.
- Check custom gradients against a two-sided nudge in 64-bit precision, with a nudge near $10^{-5}$.

Exact slopes still only describe the immediate surroundings of the current weights. How far to step, and in which direction once noise and curvature get involved, is the subject of the next chapter.
