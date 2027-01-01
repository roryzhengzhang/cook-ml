---
title: "Support Vector Machines"
description: "How support vector machines choose a boundary: margins, slack, hinge loss, support vectors, kernels, the RBF kernel and the cost of training."
sidebar:
  order: 10
  label: "Support Vector Machines"
lastUpdated: 2026-12-31
---

When two classes are well separated, you can usually draw many different boundaries between them, and every one gets the training data exactly right. Training error can't tell those boundaries apart. New examples will, though, because a line that squeezes past the training points is likely to get some of their future neighbors wrong.

That leaves us to choose on some other grounds. The **support vector machine**, or SVM, prefers the boundary that leaves the most empty space on both sides.

Real classes overlap, so we'll also have to decide what to do when no clean gap exists. Later in the chapter, the same method learns curved boundaries by comparing examples with each other. That makes it flexible, and it also makes it slow on large datasets.

## The margin

To prefer the boundary with the most room, we first have to measure the room. The natural thing to measure is the distance from the boundary to the nearest training point, since that's the point most at risk. This distance is called the **margin** of the boundary.

As in [logistic regression](/tutorials/machine-learning-basics/logistic-regression/#decision-boundaries), the boundary is the set of points where the score $z = w \cdot x + b$ is zero. The sign of the score picks the class. In this chapter the labels are $y = +1$ and $y = -1$ instead of 1 and 0. This keeps the formulas short, because a prediction is right exactly when $y$ and $z$ have the same sign, which means $y z > 0$.

The score isn't a distance yet. Multiply $w$ and $b$ by ten and every score becomes ten times larger, while the boundary stays where it was. What we need is how much the score changes per unit of distance. Moving one unit straight away from the boundary changes the score by the length of $w$, so dividing by that length turns a score into a distance:

$$
\text{distance from } x \text{ to the boundary} = \frac{|w \cdot x + b|}{\lVert w \rVert}, \qquad \lVert w \rVert = \sqrt{w_1^2 + w_2^2 + \cdots + w_d^2}
$$

Let's try it on some made-up peaches. Each one is rated from 0 to 10 for softness ($x_1$) and redness ($x_2$), and we want to separate the ripe ones from the unripe ones.

One option is to ignore softness and call a peach ripe when its redness is above 4.5. This makes no mistakes, but a ripe peach with redness 5 sits only 0.5 away from the line. The line $x_1 + x_2 - 10 = 0$ makes no mistakes either. Its nearest peach has softness 7 and redness 1, at a distance of $|7 + 1 - 10| / \sqrt{1^2 + 1^2} \approx 1.41$. That's a lot more room, and we can still do better.

## Maximum margin classifiers

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#maximum-margin-classifiers" data-from="A new ripe peach has to be more than 2 points away" data-to="could be enough.">Why does a wider margin help on new examples?</p>
</aside>

Trying lines by hand won't get us far. We want to state "the widest gap" as a problem that a computer can solve.

Since rescaling $w$ and $b$ doesn't move the boundary, we're free to choose the scale. The convenient choice makes the closest points score exactly $+1$ or $-1$. Put that score into the distance formula and the margin is simply $1 / \lVert w \rVert$. The widest margin therefore belongs to the smallest weights that still give every training point a score of at least 1 on its own side:

$$
\min_{w,\,b} \; \frac{1}{2} \lVert w \rVert^2 \quad \text{such that} \quad y^{(i)} \left( w \cdot x^{(i)} + b \right) \ge 1 \text{ for every } i
$$

Squaring the length and halving it doesn't change which $w$ is best. It just makes the slope easier to work with. The whole problem is shaped like a bowl, so there is a single best boundary and a solver won't get stuck on a worse one.

For the peaches, the answer is $w = (0.3, 0.4)$ and $b = -3.5$. The length of $w$ is $\sqrt{0.09 + 0.16} = 0.5$, which puts the margin at $1 / 0.5 = 2$. The right panel of the figure below shows this boundary, and the left panel shows the redness rule from before.

<div id="peaches-figure"></div>

![Two boundaries without training errors](/images/machine-learning-basics/18g-two-boundaries.png)

Every ripe peach in the training data is now at least 2 rating points from the line. A new ripe peach has to be more than 2 points away from all of them before it can land on the wrong side, and the same goes for unripe ones. With the redness rule, being just over half a point away could be enough.

The circled peaches are the ones that stop the gap from growing. All three have a score of $+1$ or $-1$. For the ripe one, $0.3 \times 7 + 0.4 \times 6 - 3.5 = 1$.

Distances also depend on units, just as they did for nearest neighbors. If redness were rated from 0 to 100, it would dominate the distances, and the widest gap would belong to a line that nearly ignores softness. [Scaling the features](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling) comes first here too.

## Soft margins

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#soft-margins" data-from="sets the price of slack" data-to="no longer on just the closest few.">What does the parameter C control in an SVM?</p>
</aside>

Requiring every training point to clear the gap is strict. If the classes overlap, no boundary can do it and the problem has no solution. Even when one exists, a single odd example can decide where it goes.

Suppose one ripe peach is firm and pale, with softness 5 and redness 3, right next to the unripe ones. A line can still separate the two groups, but it has to squeeze through a tiny gap. Getting that one peach right shrinks the margin from 2 to 0.2, ten times narrower than before.

It may be wiser to let the odd peach be wrong. A **soft margin** allows each point to fall short of a score of 1, and charges for the shortfall. The amount for point $i$ is called its **slack**, written $\xi_i$ (the Greek letter xi).

$$
\min_{w,\,b,\,\xi} \; \frac{1}{2} \lVert w \rVert^2 + C \sum_{i=1}^{n} \xi_i \quad \text{such that} \quad y^{(i)} z^{(i)} \ge 1 - \xi_i \text{ and } \xi_i \ge 0
$$

A slack of zero means the point is on the edge of the gap or clear of it. Between 0 and 1, it's inside the gap but still on the correct side. Anything above 1 is a mistake.

Now that points can sit inside the gap, the margin can't be the distance to the nearest one anymore. From here on it means the distance from the boundary to the edge of the gap, where the score is $+1$ or $-1$. That's still $1 / \lVert w \rVert$.

The number $C$ sets the price of slack, and we can use it to check whether the odd peach is worth chasing. The narrow line has $w = (3, 4)$ and no slack, so it costs $\frac{1}{2} \times 25 = 12.5$ whatever $C$ is. If we keep the old wide line instead, the weights cost only $\frac{1}{2} \times 0.25 = 0.125$. The odd peach scores $-0.8$ there, so its slack is 1.8. At $C = 1$ the wide line costs $0.125 + 1.8 = 1.925$, far less than 12.5, so the SVM keeps it. At $C = 1000$ that same slack costs 1,800, and the narrow line is the cheaper one.

![The same peaches under three values of C](/images/machine-learning-basics/18g-soft-margins.png)

In the right panel, $C = 0.01$ makes slack so cheap that the SVM accepts a lot of it in return for a much wider margin. Ten of the thirteen peaches end up inside the gap or past it. Only the odd one is misclassified. The boundary now depends on nearly all the points, though, and no longer on just the closest few.

As in scikit-learn's logistic regression, $C$ works in the opposite direction from $\lambda$ in [ridge regression](/tutorials/machine-learning-basics/generalization/#ridge-regression). A large $\lambda$ holds the weights down, while a large $C$ lets them grow to fit the training data. We can't read the right value off a plot of the training set, so it's normally picked by [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation).

## Hinge loss

The soft margin looks very different from linear and logistic regression, where we wrote down a loss and minimized it. It can be rewritten in that form, though. That makes the methods easier to compare, and it means we can train an SVM with gradient descent.

At the best solution no point pays for more slack than it needs. If its signed score $y z$ is already 1 or more, the slack is zero. Otherwise the slack is whatever is missing, $1 - y z$. That amount is the **hinge loss**:

$$
L(y, z) = \max(0,\; 1 - y z)
$$

Put it in place of $\xi_i$ and the conditions after "such that" disappear. What remains is a squared penalty on the weights plus $C$ times the total loss:

$$
\min_{w,\,b} \; \frac{1}{2} \lVert w \rVert^2 + C \sum_{i=1}^{n} \max\left(0,\; 1 - y^{(i)} z^{(i)}\right)
$$

Logistic regression with a ridge penalty has the same form, with cross entropy as the loss.

Being right isn't always enough to get a loss of zero. Take three points with signed scores of 2, 0.5 and −1. The first is clear of the gap and costs nothing. The second is on the correct side but inside the gap, so its loss is 0.5. The third is on the wrong side and has a loss of 2.

![Hinge loss and cross entropy](/images/machine-learning-basics/18g-hinge-and-cross-entropy.png)

[Cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy) can be written with the signed score too. Logistic regression gives the correct class a probability of $\sigma(yz)$, so the loss is $-\log \sigma(yz)$. For the same three points that comes to about 0.13, 0.47 and 1.31. The two losses agree that the third point is the worst, and both grow in nearly a straight line as mistakes get worse. They treat the first point differently. Cross entropy can still be lowered by raising its score further, while its hinge loss is already zero.

One drawback of the SVM is that its score isn't a probability. Hinge loss only asks for a score of at least 1 on the correct side, so nothing in training ties the size of the score to how often the prediction is right. A score of 2 tells you the point is clear of the gap, but you can't turn that into "90% sure" without fitting a separate [calibration](/tutorials/machine-learning-basics/evaluation-metrics/#calibration) step afterward.

To train the model, we step downhill on the penalty and on the loss of every point that still has some. The penalty shrinks $w$ a little. Each point with $yz$ below 1 adds a small multiple of $y\,x$ to $w$ and the same multiple of $y$ to $b$, which raises that point's signed score. At exactly 1 the hinge has a corner and no single slope, and it's fine to use zero there.

```python
import numpy as np
from sklearn.svm import SVC

def fit_linear_svm(X, y, C=1.0, lr=0.01, steps=5000):
    mean = X.mean(axis=0)
    A = X - mean                          # centering helps it settle faster
    w, b = np.zeros(X.shape[1]), 0.0
    for t in range(steps):
        short = y * (A @ w + b) < 1       # points with some hinge loss
        step = lr / (1 + t / 100)         # smaller and smaller steps
        w = w - step * (w - C * (y[short] @ A[short]))
        b = b + step * C * y[short].sum()
    return w, b - w @ mean                # undo the centering

X = np.array([[7, 6], [9, 5], [5, 8], [8, 8], [6, 9], [9, 9],
              [3, 4], [7, 1], [1, 2], [4, 2], [1, 4], [5, 1]])
y = np.array([1] * 6 + [-1] * 6)

w, b = fit_linear_svm(X, y)
print("ours        ", w.round(2), round(b, 2))

check = SVC(kernel="linear", C=1.0).fit(X, y)
print("scikit-learn", check.coef_[0].round(2), check.intercept_[0].round(2))
```

After rounding, both lines print the same weights, 0.3 and 0.4, with an intercept of $-3.5$. The steps have to shrink because of that corner in the loss. Near the best boundary the slope doesn't fade to zero. It jumps each time a point crosses a score of 1, so with a fixed step size the boundary would keep jittering around the best one.

## Support vectors

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#support-vectors" data-from="A point that&#x27;s clear of the gap has no loss" data-to="inside it, or on the wrong side.">Which training points determine an SVM&#x27;s boundary?</p>
</aside>

It's useful to know which training examples a model actually depends on. They're the first ones to check for wrong labels. An SVM makes them easy to find, because many of the training points have no effect on the boundary.

The best boundary is a balance. The penalty pulls the weights toward zero, and the training points push back. A point that's clear of the gap has no loss and a flat slope, so it doesn't push at all. Nine of the twelve peaches from [the first figure](#peaches-figure) are like that. You could delete all nine and train again, and the boundary would come out the same.

The **support vectors** are the training points that do push, so they alone determine the boundary. They sit on the edge of the gap, inside it, or on the wrong side. A point exactly on the edge has no loss yet, but it would start to have some if the gap grew any wider. That's enough for it to hold the boundary in place. Each push is a multiple of $y\,x$, as in the training step above. At the best boundary the pushes exactly balance the pull of the penalty, which is $w$ itself, so the weights are the sum of the pushes:

$$
w = \sum_{i} \alpha_i \, y^{(i)} x^{(i)}
$$

Here $\alpha_i$ says how hard point $i$ pushes. It's zero for every point clear of the gap. It can never go above $C$, because the hinge loss is never steeper than 1 and $C$ multiplies it. With a small $C$, the cap limits how far one odd example can drag the boundary. A very large $C$ hardly limits anything. The odd peach needed an $\alpha$ of 12.5 to end up on the right side, which $C = 1000$ allows and $C = 1$ doesn't.

The original twelve peaches have three support vectors. The ripe one at $(7, 6)$ has $\alpha = 0.125$. The unripe ones at $(3, 4)$ and $(7, 1)$ have 0.075 and 0.05. Adding them up gives back the weights we found earlier:

$$
0.125 \begin{pmatrix} 7 \\ 6 \end{pmatrix} - 0.075 \begin{pmatrix} 3 \\ 4 \end{pmatrix} - 0.05 \begin{pmatrix} 7 \\ 1 \end{pmatrix} = \begin{pmatrix} 0.3 \\ 0.4 \end{pmatrix}
$$

Logistic regression never ignores a point completely, because cross entropy never quite reaches zero. Since an SVM ignores so many points, you might expect it to ignore bad data as well. But a mislabeled example often ends up on the wrong side of the boundary, and every training point there is a support vector. It pushes as hard as $C$ allows.

## Kernels

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#kernels" data-from="Training and prediction only ever use" data-to="without building the new features.">What is the kernel trick?</p>
</aside>

For some classes, no straight line comes close to separating them, and allowing slack only means accepting a lot of mistakes. We could add new features by hand, as we did for linear regression in the section on [nonlinear features](/tutorials/machine-learning-basics/linear-regression/#nonlinear-features), but the number of possible features grows quickly.

Think about which rooms feel comfortable. The good ones are near some ideal temperature and humidity, and the bad ones are all around them, because a room can be too cold, too hot, too dry or too damp. In the made-up data below, both features are measured as a difference from the ideal and scaled. On the 100 rooms in the plot below, a linear SVM gets 60% right, which is no better than calling every room uncomfortable.

![A ring before and after squaring the features](/images/machine-learning-basics/18g-ring-and-squared-features.png)

Squaring both features fixes it. A room far from the ideal in any direction now has at least one large value, so a straight line separates the two groups. Drawn back in the original units, that line is the closed curve around the comfortable rooms.

With 100 features, the squares and pairwise products already come to 5,050 new columns, and cubes would add many more. An SVM has a way around this. Replace $w$ with its sum over support vectors and the score becomes

$$
z = \sum_i \alpha_i \, y^{(i)} \left( x^{(i)} \cdot x \right) + b
$$

The dot in $x^{(i)} \cdot x$ stands for a **dot product**, where you multiply matching features and add up the results. It's the same calculation as in $w \cdot x$, this time between two examples. The new point $x$ enters the score only through its dot products with training points. The same is true while the $\alpha$ values are being learned. The deep dive on [the dual problem](#the-dual-problem) shows the formula for that step. Training and prediction only ever use the features through dot products between pairs of examples. Suppose we expand each example into a longer list that includes the squares and products. If there's a cheaper way to get the dot product of two of those lists, we can have the curved boundary without building the new features.

For squares and products there is such a shortcut, which is to square the ordinary dot product. Take $x = (1, 2)$ and $x' = (3, 1)$. Their dot product is $1 \times 3 + 2 \times 1 = 5$, and squaring it gives 25. The long way starts by expanding each point to $(x_1^2,\; x_2^2,\; \sqrt{2}\,x_1 x_2)$. Then the dot product is

$$
(1,\, 4,\, 2\sqrt{2}) \cdot (9,\, 1,\, 3\sqrt{2}) = 9 + 4 + 12 = 25.
$$

The $\sqrt{2}$ is there to make the two sides match. With 100 features, the shortcut takes about 100 multiplications, and the expanded version has 5,050 columns to go through.

A function like this, which takes two original points and returns the dot product of their expanded versions, is called a **kernel** and written $K(x, x')$. Swapping it in for the plain dot product is known as the **kernel trick**:

$$
z = \sum_i \alpha_i \, y^{(i)} K(x^{(i)}, x) + b
$$

You can often read a kernel as a measure of similarity. Each support vector votes for its own class, and its vote counts for more when the kernel rates the new point as similar. That reading is loose for the squared dot product, which also grows when the points are simply far from zero. It fits the next section's kernel better.

Because we never build the expanded features, we don't get a list of weights for them either. To make a prediction, the model has to keep every support vector along with its label and its $\alpha$.

<details class="cm-collapse" id="the-dual-problem">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">The dual problem</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The soft margin problem has one unknown per feature, plus the intercept and the slacks. The **dual** is an equivalent way to write it, with one unknown $\alpha_i$ per training point:

$$
\max_{\alpha} \; \sum_i \alpha_i - \frac{1}{2} \sum_i \sum_j \alpha_i \alpha_j \, y^{(i)} y^{(j)} \left( x^{(i)} \cdot x^{(j)} \right) \quad \text{such that} \quad 0 \le \alpha_i \le C, \;\; \sum_i \alpha_i y^{(i)} = 0
$$

Each $\alpha_i$ comes from the constraint on point $i$. When a point clears the gap with room to spare, its constraint isn't holding anything back, so $\alpha_i = 0$. Setting the slope with respect to $w$ to zero gives $w = \sum_i \alpha_i y^{(i)} x^{(i)}$. The slope with respect to $b$ gives the condition that the two classes push equally hard, and the price of slack gives the upper limit $C$.

The data enters only through $x^{(i)} \cdot x^{(j)}$, which is why a kernel can take its place.

At the solution, the two versions have the same value. The peaches have $\alpha$ values of 0.125, 0.075 and 0.05. The two classes balance, since $0.075 + 0.05 = 0.125$, and the total is 0.25. The double sum equals $\lVert w \rVert^2 = 0.25$, so the dual value is $0.25 - 0.125 = 0.125$. The original problem gives $\frac{1}{2} \times 0.25 = 0.125$ as well.

Not every similarity function can be used as a kernel. If $K$ really is a dot product of expanded points, we can add those points up with any weights $c_i$, and the squared length of the result is $\sum_i \sum_j c_i c_j K(x^{(i)}, x^{(j)})$. A squared length can't be negative. So a valid kernel has to be symmetric and keep that sum at zero or above for every choice of points and weights.

</details>

## The RBF kernel

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#the-rbf-kernel" data-from="When γ is 0.01" data-to="looks like on a map.">How does gamma affect an RBF kernel SVM?</p>
</aside>

Squares only help when the boundary really has that kind of shape, and we rarely know the shape in advance. A more general kernel makes similarity depend on distance alone, so that nearby points count a lot and faraway ones hardly at all. The usual choice is the **RBF kernel**, short for radial basis function and also called the Gaussian kernel:

$$
K(x, x') = \exp\left( -\gamma \, \lVert x - x' \rVert^2 \right)
$$

A point's similarity to itself is 1, and it falls toward 0 as the distance grows. How fast it falls is set by $\gamma$ (gamma). With $\gamma = 1$, a point at distance 0.5 has a similarity of 0.78. At distance 1 it drops to 0.37, and at distance 2 it's down to 0.02. A larger $\gamma$ shortens the reach of every support vector.

This is a kernel in the same sense as before, because it equals the dot product of two expanded points. The difference is that the list of expanded features never ends. We could never write all those columns out, but the kernel still takes one short calculation.

The result has a lot in common with [nearest neighbors](/tutorials/machine-learning-basics/learning-from-data/#nearest-neighbors), where a new case is judged by the old cases around it. Here only the support vectors take part. Their votes fade with distance, and training decides how much each one counts.

To see what the reach does, we made up 150 more rooms, with enough noise that the two groups overlap. We kept $C = 1$ and tested each model on another 5,000 rooms.

![RBF boundaries for three values of gamma](/images/machine-learning-basics/18g-rbf-gamma.png)

When $\gamma$ is 0.01, every room looks similar to every other one, so the score barely changes from room to room. At this $C$ the model calls all rooms uncomfortable, which is the more common label. Raising $C$ to 100 would let it draw a sensible boundary even with that long reach, because larger $\alpha$ values magnify the small differences. When $\gamma$ is 30, the reach is so short that the comfortable area breaks up into small islands, many of them around a single room. Training accuracy climbs to 98% and test accuracy drops to 76%, barely above the 73% you'd get by always answering "uncomfortable". The islands are what [overfitting](/tutorials/machine-learning-basics/generalization/#overfitting-and-underfitting) looks like on a map.

The middle value reaches 89% on the test rooms. The noise we added keeps even the true boundary from doing much better than that.

Because gamma and $C$ affect each other, they're usually searched together by cross validation, trying values that go up by a factor of ten, such as 0.01, 0.1, 1 and 10. Since everything rests on distance, an unscaled feature can ruin an RBF model as easily as it ruined nearest neighbors. It's also worth fitting a linear SVM first. If the curved one isn't clearly better on validation data, the linear model is smaller, faster and easier to explain.

## Training cost

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/support-vector-machines/#training-cost" data-from="A kernel compares examples in pairs" data-to="compared with every support vector.">Why do kernel SVMs scale poorly to large datasets?</p>
</aside>

Kernels save us from building features, but their cost grows quickly with the number of examples.

A kernel compares examples in pairs, so $n$ training examples have $n^2$ similarities. Stored as 8-byte numbers, the full table for 10,000 examples takes 0.8 GB, and 100,000 examples need 80 GB. Good solvers recompute parts of it as needed, but the work still grows at least roughly with the square of $n$.

Prediction can be slow too, because each new example is compared with every support vector. When classes overlap, some share of any new examples will fall inside the gap or on the wrong side, and every one of those is a support vector. The number therefore keeps growing with the data. On our noisy rooms, with $\gamma = 0.3$, 1,000 training examples led to 275 support vectors and 8,000 led to 1,980. So about a quarter of the data had to come along each time, and a prediction on the larger set costs about seven times as much.

A linear SVM avoids most of this. It can add up its support vectors into one list of weights and throw the examples away. Solvers built for the linear case scale to much larger datasets. They suit text well, since a table of [word counts](/tutorials/machine-learning-basics/naive-bayes/#word-count-models) has so many columns that a straight boundary often does the job.

Kernel SVMs are still worth trying when there are a few hundred to several thousand examples and the features are numbers on comparable scales. The [handwritten digits](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 5 fit that description. We divided the pixel values by 16 and trained on 1,347 of them with scikit-learn's default settings, and the RBF kernel got 6 of the 450 test images wrong. A linear SVM got 8 wrong. A difference of two images is too small to say which is really better.

An SVM separates only two classes at a time, so with ten digits the library trains a model for each pair of digits and lets them vote. On large tables with mixed columns, models built from many decision trees are usually the easier choice. Neural networks have mostly taken over for photos, audio and language, where there is a lot of data and the features themselves have to be learned.

## Key takeaways

- Many boundaries can have zero training error. When the classes can be separated, the SVM picks the one with the largest margin, which is the distance to the closest training point.
- With the closest points scaled to a score of $\pm 1$, the margin equals $1 / \lVert w \rVert$. Small weights and a wide gap are the same goal.
- Real data needs some slack. A large $C$ makes the boundary chase individual points, and lowering it buys a wider gap at the price of more points falling inside.
- Once a point is clear of the gap, its hinge loss is zero and it no longer affects training. Unlike logistic regression, an SVM gives you a score that can't be read as a probability.
- Only the support vectors shape the boundary. Every other training point could be removed without changing it.
- A kernel gives the dot product of expanded features without building them. The RBF kernel turns distance into similarity, and $\gamma$ controls how far each support vector reaches.
- Kernel SVMs compare pairs of examples, so they work best on small and medium datasets with scaled features.

Everything in this chapter depended on a sensible distance, and some tables don't have one, since nobody can say how far apart "renter" and "homeowner" are. The next chapter splits such tables with simple questions and then combines hundreds of those models into one.
