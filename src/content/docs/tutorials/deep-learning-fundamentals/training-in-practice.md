---
title: "Training in Practice"
description: "A working routine for training networks: first checks, learning rate tests, reading loss curves, silent bugs, mixed precision and fair comparisons."
sidebar:
  order: 6
  label: "Training in Practice"
lastUpdated: 2026-12-31
---

Most programs fail loudly. They crash, or they print something obviously wrong. A network with a bug usually trains anyway. The loss goes down, the accuracy looks plausible, and the only symptom is that the result is a few points worse than it should have been. Nobody tells you what the right number was.

That's why experienced people work in small, suspicious steps. They check each part while it's still easy to check and add complexity one piece at a time. Much of the routine here follows Andrej Karpathy's [recipe for training neural networks](https://karpathy.github.io/2019/04/25/recipe/), which remains the best short guide to the subject.

## Looking at the data

The cheapest improvements often come from an hour spent looking at examples, before any model exists. Duplicates, wrong labels, blank images and odd crops all show up quickly when you scroll through a few hundred.

Look again right before the data enters the network, after all the resizing, normalizing and augmenting. Turn one batch back into something you can see and read its labels. A surprising number of bugs live in that last stretch of code, such as images and labels shuffled separately, or color channels in the wrong order.

It also helps to build the simplest possible baseline. Guessing the most common class and fitting a linear model take minutes, and they tell you whether the network's 85% is impressive.

## First checks

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/training-in-practice/#first-checks" data-from="With ten classes and no information" data-to="about 2.30.">What should the loss be before any training on a ten-class problem?</p>
</aside>

Before a long run, a few quick tests can rule out whole families of mistakes.

**Check the starting loss.** With ten classes and no information, every class should get a probability of about 0.1, so the cross entropy should be $-\ln 0.1$, which is about 2.30. Our small digit network started at 2.31. When we made the weights of its last layer 30 times too large, it started at 5.14. A number like that means the network begins confidently wrong and will waste its first steps unlearning it.

**Overfit one batch.** Take 10 or 20 examples, switch off augmentation and dropout, and train on just those. The loss should go to nearly zero. If a network can't memorize 20 images, something is broken, and no amount of data will repair it. This one test catches wrong loss functions, frozen layers, misaligned labels and learning rates that are off by a factor of a thousand.

**Feed it zeros.** Train once with the inputs blanked out. The real data should do clearly better. If it doesn't, the network isn't using its inputs.

## Finding a learning rate

The learning rate is the setting most likely to be badly wrong, and a single short run can narrow it down. In a **learning rate range test**, you start with a tiny rate, raise it a little after every batch, and watch the loss.

![A learning rate range test](/images/deep-learning-fundamentals/20f-learning-rate-range-test.png)

At first nothing happens, because the steps are too small. Then the loss falls quickly, flattens out and finally blows up. In this run it was lowest near 0.33 and erratic soon after 1. A reasonable choice lies in the part where the loss is still falling steeply, a few times below the point where things go wrong. Here that means somewhere between 0.02 and 0.2.

The test is rough. It measures the first few hundred steps, and a rate that looks fine early can still be unstable later. Use it to find the right order of magnitude, then compare two or three values with proper runs. The [original description](https://arxiv.org/abs/1506.01186) uses it to set the bounds for a cyclical schedule.

## Reading loss curves

Plot training and validation loss from the start of every run. With some practice, the shape tells you what to try next.

![Loss curves for four situations](/images/deep-learning-fundamentals/20f-loss-curve-shapes.png)

These all come from the same small network. In the healthy run, both losses fall quickly and stay close. With a rate 30 times higher, the loss jumps up and then hovers around 2.4, which is no better than guessing. With a rate 100 times lower, it declines so slowly that after 600 steps it's only at 1.6. This one is easy to mistake for a network that's too small, and the steady slope at the end gives it away.

In the last panel, the network trained on 100 digits, some with wrong labels. Training loss goes to zero while validation loss bottoms out at 0.51 and climbs to 0.81. That calls for more data or more [regularization](/tutorials/deep-learning-fundamentals/regularization/).

Two other patterns are common in practice. A loss that drops suddenly at the start of each epoch and is flat in between suggests the network is memorizing. If validation loss is below training loss, there may be nothing wrong at all. Dropout and augmentation make training examples harder, and they're switched off for validation.

## Silent bugs

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/training-in-practice/#silent-bugs" data-from="Applying softmax before a loss" data-to="only cost half a point.">Which common mistakes barely show up in the accuracy?</p>
</aside>

We claimed that bugs can hide. To see how well, we took a small network with batch norm and dropout, planted one classic mistake at a time, and averaged test accuracy over six runs.

| Mistake | Test accuracy |
| --- | --- |
| None | 98.0% |
| Softmax applied twice | 97.5% |
| Gradients never cleared | 97.5% |
| Left in training mode for testing | 96.3% |
| Test images not rescaled like the training images | 88.3% |
| Labels in a different order from the images | 8.9% |

Only the last one is obvious. Applying softmax before a loss that already includes it, or forgetting to clear the gradients, only cost half a point. You would never spot that without the correct version next to it. On a harder problem the same mistakes can do much more damage.

Reading the code slowly helps, and so does starting from a version known to work and changing one thing at a time. If you reproduce a published model, match its reported number before you improve on it.

## The training loop

The loop itself is short, and the order of its lines matters. This one includes a schedule, clipping, validation and a saved copy of the best weights.

```python
import copy
import torch
from sklearn.datasets import load_digits
from torch import nn

torch.manual_seed(0)
data = load_digits()
X = torch.tensor(data.data / 16, dtype=torch.float32)
y = torch.tensor(data.target)
order = torch.randperm(len(X))
train, val = order[:1400], order[1400:]

model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10))
loss_fn = nn.CrossEntropyLoss()                      # expects raw scores, no softmax
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
epochs, batch = 20, 50
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * len(train) // batch)
best, best_state = float('inf'), None

for epoch in range(epochs):
    model.train()
    for i in train[torch.randperm(len(train))].split(batch):
        opt.zero_grad()
        loss_fn(model(X[i]), y[i]).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        scores = model(X[val])
        val_loss = loss_fn(scores, y[val]).item()
    if val_loss < best:
        best, best_state = val_loss, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
print((model(X[val]).argmax(1) == y[val]).float().mean().item() > 0.95)   # True
```

`model.train()` and `model.eval()` switch dropout and batch norm between their two behaviors. Leaving out the second call gives the 96.3% in the table above.

For long runs, save the optimizer and schedule along with the weights, so that you can resume after a crash without a jump in the loss.

## Speed and memory

Faster runs mean more experiments, so a little attention here pays back quickly. Check first whether the GPU is busy. If it sits idle much of the time, the bottleneck is usually loading and augmenting data on the CPU, and a faster model won't help.

**Mixed precision** does most of the arithmetic with 16-bit numbers in place of 32-bit ones. It saves memory and often doubles the speed on recent GPUs. The older 16-bit format can't hold very small gradients, so the loss is multiplied by a large factor before the backward pass and the gradients are divided by it afterwards. The newer bfloat16 format has a wider range and usually doesn't need that. [Floating point formats](/tutorials/llm-deep-dive/numerics-and-training-stability/#floating-point-formats) in LLM Deep Dive has the details.

A rough memory estimate is easy to do by hand. In 32-bit precision, each parameter takes 4 bytes for its value, 4 for its gradient and 8 for Adam's two averages. That's 16 bytes each, so a network with 25 million parameters needs about 400 MB before a single activation is stored.

When one GPU isn't enough, **data parallelism** gives each one a copy of the model and a share of the batch, and averages the gradients after every step. Larger models have to be split up themselves, which [Distributed Training](/tutorials/llm-deep-dive/distributed-training-and-parallelism/) covers.

## Fair comparisons

The point of all these runs is to decide what works, and it's easy to fool yourself. Random starts alone can move a small model by a point or more, as the spread in the [previous chapter](/tutorials/deep-learning-fundamentals/regularization/#a-comparison) showed. Run several seeds before you believe a small gain, and give the baseline the same tuning effort as the new idea.

Change one thing at a time and write down what you ran, including the code version, settings, seed and data version. Keep the test set out of every decision. Each time you choose between models by looking at it, it becomes a little more like a [validation set](/tutorials/machine-learning-basics/generalization/#validation-sets).

## Key takeaways

- Bugs in training code usually lower the result quietly. Checks have to be deliberate.
- Before a long run, look at the final inputs, check the starting loss and overfit a single batch.
- A learning rate range test finds the right order of magnitude in one short run.
- Loss curves separate a bad learning rate from underfitting and overfitting.
- Switch between training and evaluation modes, clear gradients every step and pass raw scores to the loss.
- Repeat runs with several seeds before trusting a small improvement.

Everything so far applies to any network. The next part turns to architectures, where knowing something about the data lets you build a better one.
