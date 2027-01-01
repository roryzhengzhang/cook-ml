---
title: "Neural Networks"
description: "How networks learn their own features: the perceptron, hidden layers, activation functions, backpropagation, training, regularization and convolutional networks."
sidebar:
  order: 14
  label: "Neural Networks"
lastUpdated: 2026-12-31
---

A model can only work with the features it's given. In most of the methods so far, a person had to decide what those features should be, and when a straight line didn't fit, that same person had to think of a square or a product to add.

That gets hard when the raw input is a photo or a sentence. In a photo, for example, a single pixel says almost nothing about what's in the picture. The useful features are combinations of many pixels, and nobody can write all of them down.

A neural network learns the combinations along with the final prediction. It stacks simple models so that the outputs of one become the features of the next, then adjusts all of them together to lower one loss. In return it needs more data and more computing, and there are more settings to get right. On a modest table of data, [boosted trees](/tutorials/machine-learning-basics/trees-and-ensembles/#gradient-boosting) are often just as accurate and much less work.

## The perceptron

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#the-perceptron" data-from="With both switches down, the score is just" data-to="so no choice of weights can work.">Why can&#x27;t a single linear unit learn XOR?</p>
</aside>

Networks are built from small parts, so it helps to know what one part can and can't do alone. The **perceptron**, from the 1950s, computes the linear score $z = w \cdot x + b$ and answers 1 if the score is above zero and 0 otherwise.

It learns by going through the examples one at a time. When an answer is right, nothing changes. After a wrong one, the weights move by

$$
w \leftarrow w + (y - \hat{y})\,x \qquad b \leftarrow b + (y - \hat{y})
$$

If the label was 1 and the perceptron said 0, this adds the example to the weights, which raises its score the next time around. In the opposite case the example is subtracted. [Logistic regression](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy) takes nearly the same step, with the probability $p$ in place of $\hat{y}$.

Whenever a straight line can separate the two classes, this rule is guaranteed to find one that does. Take a light with two switches that comes on when at least one is up. If the weights and intercept start at zero and the switch positions come in the order 00, 01, 10, 11, the perceptron gets all four right on its fourth pass.

Now wire the light the way it's done on a staircase, with a switch at the top and another at the bottom. Flipping either one changes the light, so it's on when exactly one switch is up. This is the "exclusive or" function, or **XOR**. The perceptron never learns this one. From the third pass on, it gets all four positions wrong every time.

A little algebra shows why more passes wouldn't help. Write $x_1$ and $x_2$ for the switches, with 1 for up. With both switches down, the score is just $b$, and the light is off, so $b$ can't be positive. Either switch alone must turn it on, which means $w_1 + b$ and $w_2 + b$ are both positive. Add those two and you get $w_1 + w_2 + 2b > 0$. Since $b$ isn't positive, $w_1 + w_2 + b$ must be positive too. But that's the score with both switches up, when the light should be off, so no choice of weights can work.

## Hidden layers

One linear score can only cut the inputs along a single straight line. If we compute several scores first, a second step can combine their answers, and together they can describe shapes no single line could.

Each small part that computes a linear score and turns it into one output is called a **unit**. The perceptron is a single unit. For the staircase light, two of them are enough to prepare the inputs for the final step. The output of the first, $h_1$, says whether at least one switch is up. The second unit's output, $h_2$, says whether both are:

$$
\begin{aligned}
h_1 &= 1 \text{ if } x_1 + x_2 - 0.5 > 0, \text{ otherwise } 0 \\
h_2 &= 1 \text{ if } x_1 + x_2 - 1.5 > 0, \text{ otherwise } 0
\end{aligned}
$$

The light is on when $h_1$ is 1 and $h_2$ is 0. That's easy to write as one more linear score, $h_1 - h_2 - 0.5$. It comes to 0.5 when exactly one switch is up and to −0.5 in the other two cases.

![The switch problem before and after a hidden layer](/images/machine-learning-basics/18k-two-switches-and-a-hidden-layer.png)

The final step, in the right panel, is still a straight line. It works now because $h_1$ and $h_2$ put both "on" cases in the same spot, where a line can cut them off from the rest. A group of units that all read the same inputs is called a **layer**. This one sits between the input and the output, so it's a **hidden layer**, and a model with at least one of them is a **neural network**.

We could have fixed XOR by adding $x_1 x_2$ as [a nonlinear feature](/tutorials/machine-learning-basics/linear-regression/#nonlinear-features), but we'd have to know that the product was the thing to add. In a network, the weights that define $h_1$ and $h_2$ can be learned from examples.

In theory, one layer with enough hidden units can get as close as you like to any continuous function over a limited range of inputs. That doesn't tell you how many units you'd need, or whether training will find the right weights. People often stack several layers instead, so later ones can reuse what earlier ones worked out. That's where the "deep" in deep learning comes from.

## Activation functions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#activation-functions" data-from="Extra layers add nothing" data-to="whose graph is not a straight line.">Why does a neural network need nonlinear activation functions?</p>
</aside>

Extra layers add nothing if all they do is take weighted sums. For example, when one layer doubles its input and the next triples it, you could have multiplied by six and skipped a layer. Full weight matrices collapse in the same way, because $(X W_1) W_2 = X (W_1 W_2)$ and the product $W_1 W_2$ is just one more weight matrix. So between the layers we need a nonlinear function, which is one whose graph is not a straight line.

The function applied to each score before it's passed on is the **activation function**, written $\phi$. A unit's output is then

$$
h = \phi(z), \qquad z = w \cdot x + b
$$

Our hidden units used a hard jump from 0 to 1. That was fine for weights chosen by hand, but it's useless for [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent). The jump is flat on both sides, so a small change in a weight usually changes nothing and the slope is zero. Three smoother choices are common.

- **Sigmoid** is the curve from [logistic regression](/tutorials/machine-learning-basics/logistic-regression/#the-sigmoid-function). It squeezes any score into the range from 0 to 1, with $\sigma(z) = 1 / (1 + e^{-z})$.
- **Tanh** has the same S shape but runs from −1 to 1, so its outputs can be centered on zero. Its formula is $(e^z - e^{-z}) / (e^z + e^{-z})$.
- **ReLU**, short for rectified linear unit, is $\max(0, z)$. Positive scores pass through untouched and negative ones become zero.

![Three activation functions and their slopes](/images/machine-learning-basics/18k-activation-functions.png)

The slope matters because it's what gradient descent has to work with. Sigmoid's slope is never more than 0.25, and at a score of 5 it's down to about 0.007. Tanh does better near zero and then flattens out as well. ReLU keeps a slope of 1 for every positive score, and it's cheap to compute. Most networks use it or a smoother relative in their hidden layers.

The drawback of ReLU is what happens with negative scores. A unit that scores below zero on every training example is called a dead unit. Its slope is zero every time, so its weights stop updating and it may never recover.

The output layer follows the task. A plain linear score suits an amount, sigmoid suits a yes or no, and [softmax](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) handles several categories.

## The forward pass

A network can have thousands of units, and computing them one by one would be slow. Going from the inputs to the predictions is called the **forward pass**, and matrix multiplication lets it handle a whole layer and a whole group of examples at once.

Put $n$ examples in the rows of $X$, as in [linear regression](/tutorials/machine-learning-basics/linear-regression/#several-features). A network with one hidden layer then computes

$$
\begin{aligned}
Z &= X W_1 + b_1 \\
H &= \phi(Z) \\
S &= H W_2 + b_2
\end{aligned}
$$

where $\phi$ is the activation function, applied to every number separately. Each column of $W_1$ holds the weights of one hidden unit. $H$ has a row per example, just like $X$, only with learned features in its columns. $S$ holds the output scores.

The shapes have to line up from one step to the next. Say we process 50 images of handwritten digits at once, with 64 pixel values each, 32 hidden units and 10 possible digits. Then $X$ is 50 × 64 and $W_1$ is 64 × 32. The inner sizes agree, and the product gives 32 hidden values for each of the 50 images. Multiplying that 50 × 32 array by $W_2$, which is 32 × 10, leaves one score per digit for each image. The intercepts $b_1$ and $b_2$ have 32 and 10 entries. Altogether that's $64 \cdot 32 + 32 + 32 \cdot 10 + 10 = 2{,}410$ numbers to learn.

## Backpropagation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#backpropagation" data-from="We could nudge each weight a little" data-to="about as much work as the forward pass.">Why is backpropagation faster than testing each weight on its own?</p>
</aside>

Gradient descent needs to know how the loss would change if each weight moved a little. That's harder here than in linear regression, because a weight in the first layer affects the loss only through everything that comes after it.

We could nudge each weight a little and run the network again to see what happens. For the small digit network, that's 2,410 extra forward passes for a single step. **Backpropagation** gets every slope in one trip backward through the network, for about as much work as the forward pass.

The method rests on the chain rule from calculus. When one quantity affects another through a chain of steps, you multiply the slopes along the chain. Here's a network small enough to follow, with one input, one ReLU hidden unit and one output, trained with squared error. The input is $x = 3$ and the label is $y = 4$. We start from $w_1 = 1$, $b_1 = -1$, $w_2 = 0.5$ and $b_2 = 0$.

![A forward pass and the slopes sent back](/images/machine-learning-basics/18k-forward-and-backward-pass.png)

Raise $w_1$ by a tiny amount. The input is 3, so $z$ goes up three times as much. ReLU passes that on unchanged, since $z$ is positive. Then $w_2$ cuts it in half. The prediction is 3 too low, so raising it lowers the loss, and the slope of squared error there is $2(\hat{y} - y) = -6$. Multiply these together and the slope for $w_1$ is

$$
\frac{\partial L}{\partial w_1}
= \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial h} \cdot \frac{\partial h}{\partial z} \cdot \frac{\partial z}{\partial w_1}
= -6 \cdot 0.5 \cdot 1 \cdot 3 = -9
$$

Each factor is called a **partial derivative**, which just means a slope with everything else held still. You can check the answer directly. Raise $w_1$ by 0.01 and the loss drops from 9 to about 8.910, close to the 0.09 that a slope of −9 predicts.

The saving comes from sharing. The slope for $b_1$ starts with the same three factors, and the slope for $w_2$ starts with the same −6. Working from the loss backward, we compute each shared piece once and hand it to the layer before. When a hidden unit feeds several outputs, the slopes coming back from all of them are added up.

With matrices, let $D_2$ hold the slope of the loss at every output score in $S$, with one row per example, and let $D_1$ hold the slopes at the hidden scores in $Z$. Then

$$
\begin{aligned}
\frac{\partial L}{\partial W_2} &= H^\top D_2 \\
D_1 &= (D_2 W_2^\top) \odot \phi'(Z) \\
\frac{\partial L}{\partial W_1} &= X^\top D_1
\end{aligned}
$$

Here $\phi'(Z)$ is the slope of the activation at each score, and $\odot$ multiplies two arrays entry by entry. The middle line sends the slopes back through the weights and shrinks or blocks them where the activation is flat. Each weight's gradient is the value that came into it times the slope that came back to its output, summed over the examples. For an intercept, just sum the slopes. The incoming values have to stay in memory until the backward pass reaches them, which is a big reason training needs more memory than prediction.

On our small network, the matrix formulas give the same four slopes as the figure, and they work for layers of any size. In practice, libraries such as PyTorch run the backward pass for you.

```python
import numpy as np

x, y = np.array([[3.0]]), np.array([[4.0]])
W1, b1 = np.array([[1.0]]), np.array([-1.0])
W2, b2 = np.array([[0.5]]), np.array([0.0])

Z = x @ W1 + b1
H = np.maximum(0, Z)
pred = H @ W2 + b2

D2 = 2 * (pred - y)            # slope of squared error
D1 = (D2 @ W2.T) * (Z > 0)     # back through W2 and ReLU
grads = [x.T @ D1, D1.sum(0), H.T @ D2, D2.sum(0)]
print([g.item() for g in grads])   # [-9.0, -3.0, -12.0, -6.0]
```

## The training loop

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#the-training-loop" data-from="Plain gradient descent can be slow" data-to="its own step size.">How does Adam differ from plain gradient descent?</p>
</aside>

Knowing the slopes gets us one step, and a useful network may need thousands. Each one takes a mini-batch forward, computes the loss, runs backpropagation and updates the weights. Going once through all the training data is an **epoch**. For example, with 1,000 examples in batches of 50, that's 20 steps.

In linear and logistic regression, every low spot of the loss is as low as it gets, so gradient descent can't get stuck in a poor one. A network's loss has many low spots of different depths, and where you end up depends on the random starting weights. In large networks, most of those places tend to be about equally good. Small networks get stuck in poor ones more often. Either way, try several random seeds before you trust a small improvement.

Plain gradient descent can be slow, because it forgets everything between steps. For example, if the loss is shaped like a long, narrow valley, the slope mostly points across it, so the weights bounce around and creep forward. **Momentum** makes use of the earlier gradients too. It keeps a running total of them, called the velocity $v$, in which older gradients count less and less. Each step then moves along $v$:

$$
v \leftarrow \beta v + g \qquad w \leftarrow w - \eta v
$$

where $g$ is the current gradient and $\beta$ is often 0.9. Sideways pushes that keep changing sign cancel out, while steady ones build up.

Gradients can also be much larger for some weights than for others, so one learning rate rarely suits them all. **Adam** averages recent gradients much as momentum does, and it also gives every weight its own step size. It does this by tracking the average square of each weight's gradient and dividing by the square root:

$$
w \leftarrow w - \eta\,\frac{\hat{m}}{\sqrt{\hat{s}} + \epsilon}
$$

Here $\hat{m}$ is the running average of the gradient and $\hat{s}$ that of its square. Both averages start at zero, which makes them too small in the first steps, and the hats mean they've been corrected for that. The tiny $\epsilon$ prevents division by zero. For example, a weight whose gradients stay around 0.001 then moves about as fast as one whose gradients are around 1.

We trained the digit network on 1,000 of the [small scans](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 5. The table shows cross entropy on 400 validation images, averaged over five random starts.

| Method | After 1 epoch | After 5 epochs | After 20 epochs |
| --- | --- | --- | --- |
| Plain, learning rate 0.1 | 2.21 | 1.32 | 0.28 |
| Plain, learning rate 1 | 1.52 | 0.35 | 0.09 |
| Momentum, learning rate 0.1 | 1.51 | 0.19 | 0.12 |
| Adam, learning rate 0.01 | 1.18 | 0.21 | 0.12 |

At the same learning rate of 0.1, momentum is far ahead of the plain version from the first epoch. Raise the plain learning rate to 1, though, and it matches momentum after one epoch, falls behind by the fifth and has the lowest loss by the twentieth. So part of what looks like a better method is really a better step size. Adam is popular because it tends to work tolerably well before you've tuned anything. With any of them, adjust the learning rate first.

## Stable training

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#stable-training" data-from="When those factors are mostly below 1" data-to="can ruin the weights.">What causes vanishing and exploding gradients?</p>
</aside>

Backpropagation multiplies one factor after another, layer by layer. When those factors are mostly below 1, the product shrinks toward nothing by the time it reaches the early layers, which then barely learn. That's a **vanishing gradient**. For example, ten sigmoid layers can shrink a slope by $0.25^{10}$, about one in a million, before we've even counted the weights. Factors above 1 cause the opposite trouble, an **exploding gradient**, where a single huge step can ruin the weights.

A lot depends on the starting weights. For one thing, they can't all be equal. When two hidden units match in both the weights coming in and the weights going out, they compute the same value and receive the same gradient, so they stay identical forever. Start every weight at the same number and a whole layer ends up doing the work of one unit. Starting everything at zero is worse still with ReLU. The hidden values and the slopes coming back to them are all zero, so no weight ever moves. Random starting weights avoid both problems.

The size of the starting weights matters as well, because it decides whether the numbers grow or shrink from layer to layer. A score adds up $n_{\text{in}}$ products, one for each input to the unit. If the weights average zero and have standard deviation $\sigma$, the typical squared score is $n_{\text{in}}\,\sigma^2$ times the typical squared input. ReLU then throws away about half of that by zeroing the negative scores. To come out the same size as we went in, we need $n_{\text{in}}\,\sigma^2 / 2 = 1$, or

$$
\sigma = \sqrt{2 / n_{\text{in}}}
$$

This is called **He initialization**. With 100 inputs, for example, it gives 0.14. To see the difference, we built untrained networks with 20 hidden layers of 100 units and measured the gradient on 200 digits. For each layer, its size is the square root of the sum of its squared entries.

| Activation | Starting $\sigma$ | First hidden layer | Last hidden layer |
| --- | --- | --- | --- |
| Sigmoid | $\sqrt{1/n_{\text{in}}}$ | 0.0000000000004 | 0.19 |
| ReLU | $\sqrt{2/n_{\text{in}}}$ | 0.69 | 2.1 |
| ReLU | $\sqrt{4/n_{\text{in}}}$ | 960 | 5,200 |

With sigmoid, the first layer gets essentially nothing. The last two rows differ only in the starting weights. For a unit with 100 inputs, $\sigma$ goes from 0.14 to 0.20, which doubles $\sigma^2$. Every layer then doubles the typical square of whatever passes through it, both the values going forward and the slopes coming back.

A weight's gradient is the value coming in times the slope coming back. The layers before the weight have enlarged the value, and the layers after it have enlarged the slope. Counting the output layer, that's 20 layers between them, wherever in the network the weight sits. Twenty doublings make the square of the gradient about a million times larger. Take the square root, and the gradient itself is about a thousand times larger. The table shows somewhat more than that, because the larger scores also change the slopes at the output, where the backward pass starts.

A good start doesn't last by itself, since the weights move during training. **Normalization** keeps the sizes in check by rescaling the scores inside the network. Layer normalization takes all the values one example has in a layer, subtracts their mean and divides by their standard deviation, which turns each score $z$ into $(z - \mu) / \sigma$. In the last network of the table, that brings the first layer's gradient from 960 down to 0.40. Batch normalization does the same for each unit across the examples in the batch, and at prediction time, when there may be only one example, it uses averages saved during training. For the occasional explosion that still happens, **gradient clipping** scales the whole gradient down whenever its size passes a limit.

## Regularization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#regularization" data-from="During training, dropout sets" data-to="nothing is dropped.">How does dropout help against overfitting?</p>
</aside>

Networks often have more weights than training examples, so they can memorize the noise along with the pattern. Two of the usual remedies for [overfitting](/tutorials/machine-learning-basics/generalization/#overfitting-and-underfitting) carry over from earlier models, and a third was made for networks.

**Weight decay** is the squared penalty from [ridge regression](/tutorials/machine-learning-basics/generalization/#ridge-regression). Adding $\frac{\lambda}{2}\sum w^2$ to the loss means that plain gradient descent shrinks every weight by a small fraction, $\eta\lambda$, at each step. Adam rescales the gradient, penalty included, so the shrinking is no longer even. [AdamW](/tutorials/llm-fundamentals/pretraining-at-scale/#adamw) avoids that by shrinking the weights in a separate step, which often works better.

[Early stopping](/tutorials/machine-learning-basics/generalization/#hyperparameter-search) watches the validation loss and keeps the weights from the step where it was lowest.

The remedy made for networks is [dropout](/tutorials/llm-fundamentals/pretraining-at-scale/#dropout). During training, dropout sets a random share of the hidden values to zero at each step, with a fresh draw every time. Any value a unit relies on may be missing at the next step, so the network has to spread what it learns over many units. The values that survive are divided by the share kept, so their expected total stays the same. If each hidden value $h$ is dropped with probability $p$, it becomes

$$
\tilde{h} = \begin{cases} 0 & \text{with probability } p \\ h / (1 - p) & \text{otherwise} \end{cases}
$$

When the trained network makes predictions, nothing is dropped.

To compare them, we made up 80 points from two crescents, like the ones in the section on [DBSCAN](/tutorials/machine-learning-basics/clustering/#dbscan) but overlapping, and trained a network with two hidden layers of 128 units, far more than the job needs. Every version used plain Adam, and for weight decay we added the penalty to the loss.

![Overfitting and weight decay in a network](/images/machine-learning-basics/18k-overfitting-and-weight-decay.png)

In the left panel, with no regularization, the network bends its boundary until it has all 80 points right. The right panel shows its validation loss, which bottoms out early and then climbs. With weight decay, in the middle panel, some training points end up on the wrong side and the boundary is smoother. The table shows accuracy on 4,000 new points, averaged over six random starts.

| Setting | Training accuracy | Test accuracy |
| --- | --- | --- |
| No regularization, 1,500 steps | 100% | 82% |
| Dropout, half the units | 99% | 83% |
| Weight decay, $\lambda = 0.01$ | 94% | 87% |
| Early stopping | 91% | 88% |

Dropout hardly helped here, while stopping early did best. Both of the top two had some help from 400 validation points, five times as many as the network trained on. Early stopping used them to pick its step, and we used them to pick 0.01 as the best of three weight decay strengths. Another dataset could reverse the order, and extra training data often beats all of them.

## Convolutional networks

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/neural-networks/#convolutional-networks" data-from="A layer that connects every pixel" data-to="however large the image is.">Why use a convolutional layer for images instead of an ordinary one?</p>
</aside>

A layer that connects every pixel to every unit ignores the fact that the input is a picture. Every position has its own weights. For example, an edge learned in one corner has to be learned all over again in the others.

A **convolutional layer** fixes that by using one small set of weights at every position. The set is called a **filter**. A 3 × 3 filter looks at a 3 × 3 patch of the image, multiplies the nine pixels by its nine weights, adds them up with an intercept, then slides over by one pixel and does it again. For the patch whose top left pixel is in row $i$ and column $j$, the output is

$$
z_{i,j} = b + \sum_{r=0}^{2} \sum_{c=0}^{2} w_{r,c} \, x_{i+r,\, j+c}
$$

The grid of results is a **feature map**, and it shows where in the image the filter found what it responds to.

In the images here, larger numbers mean more ink. This filter responds where the ink gets heavier from left to right:

$$
\begin{bmatrix} -1 & 0 & 1 \\ -1 & 0 & 1 \\ -1 & 0 & 1 \end{bmatrix}
$$

For example, on a patch whose rows are all 0, 0, 9, it gives $3 \cdot 9 = 27$. On a patch that's 9 everywhere, the left and right columns cancel and it gives zero.

![Two hand-written filters on a handwritten 7](/images/machine-learning-basics/18k-filters-on-a-digit.png)

The figure shows a handwritten 7 and the feature maps of two filters. Purple is a positive response and green a negative one. The left-to-right filter, in the middle panel, reaches 44 along the left edge of the stem and drops to −42 on its right edge, where the ink fades out again. The other filter is the same one turned on its side, and it picks up the crossbar.

We wrote these two filters ourselves. In a real network the filter weights start out random and are learned like any others. Each layer has many filters, and each filter reads all the feature maps of the layer before. The first layers tend to pick up edges and spots, and later ones combine them into larger shapes.

Sharing saves a lot of weights. For example, going from 64 pixels to a 6 × 6 map takes 2,340 parameters in an ordinary layer, because each of the 36 outputs needs 64 weights and an intercept. One filter needs 10, nine weights and an intercept, however large the image is.

After a convolution, **pooling** shrinks the map. Max pooling splits it into small blocks, often 2 × 2, and keeps only the largest value in each. That says whether a pattern turned up in the block but not exactly where, so small shifts matter less.

We trained three small networks on the same 1,000 digits, then tested them on 397 others. We also slid those test images one pixel left or right, which no network had seen in training. Results are averaged over six random starts.

| Network | Parameters | Test accuracy | After a one-pixel shift |
| --- | --- | --- | --- |
| Ordinary layers | 2,410 | 97% | 44% |
| One convolution, pooling, ordinary output layer | 1,610 | 98% | 59% |
| Two convolutions, one maximum per final map | 2,510 | 98% | 80% |

On an image only eight pixels wide, one pixel is a big move, and the ordinary network drops from 97% to 44%. The second network's output layer has separate weights for each position in the pooled maps, so a pattern that moves to a new position meets different weights. The third keeps just the strongest response anywhere in each final map, so it holds up best, and it still loses 18 points. Adding shifted copies of the images to the training data, called **data augmentation**, usually closes more of the gap.

Convolution works well when nearby inputs belong together and the same pattern can appear anywhere, as in images and sound. The columns of a customer table, for example, have no such order.

## Key takeaways

- A perceptron draws one straight boundary, so it can't represent XOR. Two hidden units can, by turning the inputs into features that a line can separate.
- Without a nonlinear activation between them, stacked layers are no better than one. ReLU is a common default for hidden layers.
- Backpropagation runs the chain rule from the loss backward and reuses shared pieces. It finds every slope for about the cost of another forward pass.
- Momentum and Adam often speed up early training, though a well-chosen learning rate can matter more than the method.
- Gradients can vanish or explode as they pass through many layers. Careful starting weights and normalization keep their sizes reasonable.
- Early stopping, weight decay and dropout all fight overfitting. Which one helps most depends on the data, so compare them on a validation set.
- A convolutional layer uses the same small filter all over an image. It needs far fewer weights than an ordinary layer and can respond to a pattern wherever it appears, though a shift can still change the network's final answer.

[Deep Learning Fundamentals](/tutorials/deep-learning-fundamentals/) continues from here, with what it takes to train deeper networks and the architectures built for images, sequences and new data. Text brings a new difficulty, because the meaning of a word can depend on another word many sentences back. [LLM Fundamentals](/tutorials/llm-fundamentals/) uses the same layers, gradients and training loop to build networks that read and write sequences of text.
