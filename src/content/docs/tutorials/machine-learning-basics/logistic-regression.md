---
title: "Logistic Regression"
description: "How to predict a probability instead of a bare yes or no: the sigmoid, odds, maximum likelihood, cross entropy, decision boundaries, and softmax for several categories."
sidebar:
  order: 4
  label: "Logistic Regression"
lastUpdated: 2026-12-31
---

Plenty of decisions come down to yes or no. A bank approves a loan or turns it down, and a doctor orders another test or sends the patient home. A program that answers only "yes" or "no" leaves something out, though, because it doesn't say how sure it is.

That matters as soon as somebody has to act on the answer. You'd treat a 51% chance of fraud very differently from a 99% chance, and a bare "fraud" makes the two look the same. With a probability, you can decide for yourself how much certainty a decision needs.

**Logistic regression** predicts that probability. The word "regression" in the name is misleading, since people use it for classification. It starts from the same weighted sum as linear regression and adds one step at the end, so most of what you know about weights and gradient descent still applies.

## Linear scores for classes

We already have a model that turns features into a number, so it's fair to ask whether we can reuse it for yes or no questions. Write "yes" as 1 and "no" as 0, fit a line by [least squares](/tutorials/machine-learning-basics/linear-regression/#least-squares), and read the result as a probability.

To see how that goes, here are ten made-up students, with the hours each one studied for an exam and whether they passed.

| Hours | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Passed | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 1 | 1 | 1 |

The fitted line is about $\hat{y} = 0.115x - 0.133$. It rises with study time, which is sensible, and it reaches 0.5 at 5.5 hours. But it also gives a student with 12 hours a value of 1.25, and nobody has a 125% chance of passing. A line keeps climbing forever, and a probability has to stay between 0 and 1.

![A straight line fitted to yes or no labels](/images/machine-learning-basics/18d-straight-line-on-yes-no-labels.png)

The second plot shows a less obvious problem. We added an eleventh student who studied 30 hours and passed. That's no surprise, and it shouldn't change our minds about the others. But the old line would have predicted 3.3 for this student, a miss of 2.3, so the line tilts down to shrink it. Now it crosses 0.5 at 6.3 hours, and the student who studied 6 hours and passed has slipped to the wrong side.

The weighted sum itself is still worth keeping. We just have to stop reading it as a probability. Call it a **score** and write it as

$$
z = w \cdot x + b
$$

where $w$ holds the weights and $b$ is the intercept. A high score leans toward yes and a low one leans toward no. It can be any number at all, so we still need a way to turn it into a probability.

## The sigmoid function

Whatever does that conversion should keep the order of the scores, so that a higher score always gives a higher probability. It should also level off at both ends. Once a student is nearly certain to pass, more studying can't add much.

The **sigmoid** function does both.

$$
p = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

Here $p$ is the predicted probability that the answer is yes. A large positive score makes $e^{-z}$ tiny, which leaves $p$ close to 1. Go far enough below zero and $e^{-z}$ becomes huge instead, pushing $p$ toward 0. A score of exactly 0 gives $1/(1+1) = 0.5$. The curve is symmetric around that point, so scores of 2 and −2 give 0.88 and 0.12, which add up to 1.

Logistic regression is these two pieces together, a linear score followed by a sigmoid. Fitted to the ten students, it comes out as

$$
z = 0.677x - 3.72
$$

where $x$ is the hours studied. How those two numbers were found comes later. Take a student who studied 9 hours. The score is $0.677 \times 9 - 3.72 \approx 2.37$, and the sigmoid turns that into a 91% chance of passing.

![The sigmoid function](/images/machine-learning-basics/18d-sigmoid-and-exam-fit.png)

In the middle of the data, the curve and the old straight line nearly agree. They part ways at the ends, where the curve flattens and never leaves the range from 0 to 1. At 12 hours it gives 99%, where the line gave 125%.

The eleventh student doesn't bother this model either. It already gave someone with 30 hours almost a 100% chance of passing, so when we add that student and fit again, the weights barely move.

## Odds and log odds

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/logistic-regression/#odds-and-log-odds" data-from="the same extra hour adds very different amounts" data-to="gains about 17 points.">Does one more hour of studying raise every student's chance of passing by the same amount?</p>
</aside>

In linear regression a weight is easy to read. It tells you how much the prediction changes when a feature goes up by one. The sigmoid bends that relationship, so we need another way to say what a weight of 0.677 means.

It helps to switch from probabilities to **odds**, the chance that something happens divided by the chance that it doesn't.

$$
\text{odds} = \frac{p}{1 - p}
$$

People use odds when they bet. An 80% chance of winning is odds of $0.8 / 0.2 = 4$, or "4 to 1". An even chance has odds of 1.

If you solve the sigmoid formula for $z$, you get

$$
z = \log \frac{p}{1 - p}
$$

with the natural logarithm. So the linear score is the logarithm of the odds, usually called the **log odds** or the logit. Adding to a logarithm multiplies the thing inside it. When a feature goes up by one, the score goes up by $w$, and the odds get multiplied by $e^w$.

For our students, $e^{0.677} \approx 1.97$. Each extra hour roughly doubles the odds of passing, and it does so wherever the student starts.

| Hours | Odds of passing | Probability |
| --- | --- | --- |
| 1 | 0.05 | 4.5% |
| 2 | 0.09 | 8.6% |
| 5 | 0.71 | 41.6% |
| 6 | 1.40 | 58.4% |
| 9 | 10.7 | 91.4% |
| 10 | 21.0 | 95.5% |

In terms of probability, though, the same extra hour adds very different amounts. Someone going from 1 hour to 2 gains about 4 points, and so does someone going from 9 to 10. Going from 5 to 6, where the result could go either way, a student gains about 17 points.

News stories mix these up all the time. "Doubles the odds" sounds like "doubles the chance", and for rare events the two are almost the same. Odds of 1 to 99 doubled is just under a 2% chance. Starting from an even chance, doubling the odds only gets you to 67%.

The cautions about [reading coefficients](/tutorials/machine-learning-basics/linear-regression/#coefficient-interpretation) carry over. With several features, $e^w$ describes one of them changing while the others stay put, and it says nothing about cause. Maybe the students who study more also go to more lectures.

## Maximum likelihood

Next we need a way to choose the weights. Squared error compares a prediction with the right amount, but our labels only say what happened. Nobody can look up a student's true chance of passing. What we can ask is how well a set of predicted probabilities explains the results we saw.

Coin flips show the idea with a single number to choose. Suppose a bent coin lands heads 7 times out of 10, and we want to guess its chance of heads, $p$. If the flips don't affect each other, we multiply the chance of each one, so the probability of that exact sequence of results is

$$
p^7 (1 - p)^3.
$$

A fair coin, with $p = 0.5$, would produce it with probability 0.00098. With $p = 0.7$ that goes up to 0.00222, and with $p = 0.9$ it drops to 0.00048. They're all tiny because any particular sequence of ten flips is unlikely, so we only compare them with each other. Of every possible $p$, 0.7 makes our flips most probable.

The probability of the observed data, seen as something that depends on the model's settings, is called the **likelihood**. Choosing the settings that make it as large as possible is **maximum likelihood** estimation. With only ten flips, the answer can still be well off the coin's true chance.

Logistic regression treats each student as a coin with its own chance of landing "pass". The model sets that chance from the hours studied. The probability it gave to what really happened is $p$ for a student who passed and $1 - p$ for one who failed. Multiply these over all the students and you have the likelihood of the whole table.

Guessing 50% for everybody gives our ten results a likelihood of $0.5^{10} \approx 0.00098$. With $w = 0.677$ and $b = -3.72$ it's about 0.013, over 13 times higher, and no other pair of values does better. That's where those two numbers came from.

<details class="cm-collapse" id="squared-error-from-gaussian-noise">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Squared error from Gaussian noise</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Maximum likelihood also explains where the squared error in linear regression comes from. Suppose each label is the value on the line plus some random noise, and the noise follows a bell curve (a Gaussian) centered at zero with standard deviation $\sigma$. The likelihood of one label is then

$$
\frac{1}{\sqrt{2\pi}\,\sigma} \exp\left( -\frac{(y - \hat{y})^2}{2\sigma^2} \right).
$$

Take the logarithm and add up over $n$ independent examples.

$$
\text{log likelihood} = -\frac{1}{2\sigma^2} \sum_{i=1}^{n} \left( y^{(i)} - \hat{y}^{(i)} \right)^2 - n \log\left( \sqrt{2\pi}\,\sigma \right)
$$

The last term doesn't involve the weights, and the first is the sum of squared errors with a minus sign in front. Making the likelihood as large as possible is the same as making the squared error as small as possible.

A different kind of noise leads to a different loss. If large misses are more common than a bell curve allows, one option is the Laplace distribution, which has heavier tails, and the same steps end at absolute error.

</details>

## Cross entropy

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/logistic-regression/#cross-entropy" data-from="On the flat ends of the sigmoid" data-to="has almost no reason to fix it.">Why not train logistic regression with squared error?</p>
</aside>

Multiplying thousands of probabilities gives a number too small for a computer to store, so in practice we take logarithms, which turn the product into a sum. We also flip the sign, because training is usually described as making a loss small. For one example, the result is

$$
L = -\big[\, y \log p + (1 - y) \log(1 - p) \,\big].
$$

This is **cross entropy**, also called log loss. Only one of the two terms is ever active. A yes has $y = 1$, which wipes out the second term and leaves $-\log p$. For a no, what's left is $-\log(1 - p)$. Either way, the loss is minus the log of the probability the model gave to what really happened. Averaged over the training set, it's smallest at exactly the weights where the likelihood is largest.

Being wrong costs more the surer you were. Say a student passed. A model that had given them a 90% chance pays 0.11, and one that said 50% pays 0.69. At 10% the loss is 2.30, and at 1% it's 4.61. Nothing caps it, so a model that says "impossible" about something that then happens would pay an infinite price.

![Two losses for a student who passed](/images/machine-learning-basics/18d-cost-of-a-wrong-probability.png)

Squared error on the same probabilities never goes above 1, and it has a worse problem during training. Gradient descent needs a slope to follow. On the flat ends of the sigmoid, changing the score hardly changes the probability, so squared error hardly changes either. A model that gives a 1% chance to a student who passed is badly wrong and has almost no reason to fix it. In the second plot, the slope of squared error fades away on the left, where the mistakes are worst. With cross entropy it stays close to 1.

The reason shows up when we work out the slope. Take a student who passed, so $L = -\log p$. Its derivative with respect to $p$ is $-1/p$. The derivative of the sigmoid is $p(1 - p)$. The chain rule multiplies them.

$$
\frac{\partial L}{\partial z} = -\frac{1}{p} \cdot p(1 - p) = p - 1
$$

The $p$ that would have made the slope vanish cancels out. A student who failed gives $p - 0$ by the same steps, so both cases are $p - y$, the prediction minus the label. Since $z = w \cdot x + b$, one more use of the chain rule gives

$$
\frac{\partial L}{\partial w_j} = (p - y)\, x_j \qquad \frac{\partial L}{\partial b} = p - y.
$$

Linear regression with squared error has the same gradient, apart from a factor of 2 that depends on how you write the loss. What's missing this time is a formula that jumps straight to the best weights. The sigmoid gets in the way, so we go step by step with [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent) or a faster relative of it. At least the loss has a single valley, so we can't get stuck in a bad one.

### Practice: One gradient step

A full step takes only a little arithmetic if we keep to two students. The first studied 1 hour and failed, and the second studied 3 hours and passed. Both parameters start at zero and the learning rate is 1.

<details class="cm-steps not-content" data-walkthrough="one-logistic-gradient-step">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One gradient step</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How two students move the weight and the intercept.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>With w = 0 and b = 0, both scores are 0, so the model gives each student a probability of 0.5. The average cross entropy is −log(0.5) ≈ 0.693.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The errors p − y are 0.5 − 0 = 0.5 for the student who failed and 0.5 − 1 = −0.5 for the one who passed.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>For w, each error is multiplied by the hours and then averaged, which gives (0.5 × 1 − 0.5 × 3) / 2 = −0.5. For b, the average error is (0.5 − 0.5) / 2 = 0.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>A step against the gradient gives w = 0 − 1 × (−0.5) = 0.5, and b stays at 0.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>The new scores are 0.5 and 1.5, so the probabilities become 0.622 and 0.818. The average loss falls to (0.974 + 0.201) / 2 ≈ 0.588.</div></li>
</ol>
</details>

The average loss went from 0.693 to 0.588, but the student who failed is now predicted worse than before, at 62%. Only the weight moved, and with $b$ stuck at 0, a positive weight raises the score of anyone who studied at all. On the next step the errors no longer balance, so $b$ drops to −0.22 and that student's probability comes back down to 56%.

The same update, repeated many times on all ten students, gives the numbers we've been using.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def fit_logistic(X, y, learning_rate=0.1, steps=20_000):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        error = sigmoid(X @ w + b) - y
        w -= learning_rate * X.T @ error / len(y)
        b -= learning_rate * error.mean()
    return w, b

# The practice example: one step on two students.
w, b = fit_logistic(np.array([[1.0], [3.0]]), np.array([0, 1]), learning_rate=1, steps=1)
print(w, b)                                   # [0.5] 0.0

hours = np.arange(1, 11).reshape(-1, 1)
passed = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1])
w, b = fit_logistic(hours, passed)
print(w.round(3), round(b, 2))                # [0.677] -3.72
print(sigmoid(w[0] * 9 + b).round(2))         # 0.91

# C=np.inf turns off scikit-learn's default penalty.
model = LogisticRegression(C=np.inf).fit(hours, passed)
print(model.coef_.round(3), model.intercept_.round(2))   # [[0.677]] [-3.72]
```

Without that last setting, scikit-learn would give a smaller weight, because it adds the squared penalty from [ridge regression](/tutorials/machine-learning-basics/generalization/#ridge-regression) unless told otherwise. Its `C` works backward from $\lambda$, so a smaller `C` means a stronger penalty. Standardize the features before using it, or the penalty will treat them unequally.

<details class="cm-collapse" id="perfectly-separable-data">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Perfectly separable data</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Something odd happens when the features split the two classes with no overlap. Say students with 1, 2 and 3 hours all failed and those with 4, 5 and 6 all passed. Any steep enough curve centered at 3.5 hours gets everyone right, and a steeper one is always a little more confident about it. Cross entropy rewards that confidence, so there is no best weight. It grows for as long as you let training run.

| Gradient steps | Weight | Average loss |
| --- | --- | --- |
| 100 | 0.53 | 0.421 |
| 1,000 | 1.70 | 0.152 |
| 10,000 | 4.15 | 0.040 |
| 100,000 | 8.30 | 0.005 |

The model ends up claiming near certainty on the evidence of six students. This is common with many features and few rows, where some combination often separates the classes by luck. A penalty fixes it, because at some point the cost of a larger weight outweighs the tiny gain in loss. On these six students, scikit-learn's default penalty settles at a weight of 1.12.

</details>

## Decision boundaries

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/logistic-regression/#decision-boundaries" data-from="A different threshold slides the line sideways" data-to="because the weights haven't changed.">What happens to the decision boundary when you lower the threshold from 0.5 to 0.1?</p>
</aside>

At some point a probability has to become an action. The usual way is to pick a **threshold** and say yes whenever $p$ reaches it. The threshold then decides which examples count as yes, and the places where the answer flips form the model's **decision boundary**.

Start with a threshold of 0.5. The sigmoid gives 0.5 when the score is 0, so the boundary is every point where

$$
w \cdot x + b = 0.
$$

With one feature that's a single value, like 5.5 hours for our students. With two it's a straight line, and with more it's a flat surface. The probability curves, but the boundary stays straight because the score is linear.

Real data shows how the threshold changes things. scikit-learn comes with measurements from 569 breast tissue samples, each labeled benign or malignant. We used two features that describe the cell nuclei in a sample, their average radius and how much their gray level varies, called texture. The model was fitted on 398 samples, and the plot shows the other 171.

![Decision boundary at two thresholds](/images/machine-learning-basics/18d-decision-boundary-and-threshold.png)

Of the 64 malignant samples in this test set, the solid line misses 12. It also raises 4 false alarms among the 107 benign ones. Here a missed cancer is much worse than an extra checkup, so 50% is an odd place to draw the line. We might want to follow up on anything with at least a 10% chance. In terms of the score, that means

$$
z \ge \log \frac{0.1}{0.9} \approx -2.2.
$$

A different threshold slides the line sideways without turning it, because the weights haven't changed. The dashed line misses only 1 malignant sample, and it pays for that with 39 false alarms. There's no way around this kind of trade by moving the threshold alone.

We looked at test results here to show the effect. When you choose a threshold for real, do it on [validation data](/tutorials/machine-learning-basics/generalization/#validation-sets), the same way you'd choose any other setting.

A straight boundary won't suit every problem. If one class sits in the middle and the other surrounds it, no line will separate them. Adding squares and products as [nonlinear features](/tutorials/machine-learning-basics/linear-regression/#nonlinear-features) lets the boundary curve, though you have to guess which ones to add.

## Softmax regression

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/logistic-regression/#softmax-regression" data-from="Adding the same number to every score" data-to="only the gaps between scores matter.">If you add 5 to every class score, do the softmax probabilities change?</p>
</aside>

Many questions have more than two possible answers, and a single score can't rank them all. We can give each class its own weights and its own score instead. The scores then have to become probabilities that add up to 1.

**Softmax** does this. It raises $e$ to each score, which makes everything positive, and then divides by the total. For class $c$ among $K$ classes,

$$
p_c = \frac{e^{z_c}}{\sum_{j=1}^{K} e^{z_j}}
$$

where $z_c$ is the score of class $c$. Suppose we're sorting photos into cats, dogs and rabbits, and one photo gets scores of 2, 1 and −1. The exponentials are 7.39, 2.72 and 0.37, which add up to 10.48. Dividing gives 71% for cat, 26% for dog and 4% for rabbit, give or take rounding.

Adding the same number to every score multiplies every exponential by the same amount, and the division cancels it. So only the gaps between scores matter. With two classes, softmax turns into $\sigma(z_1 - z_2)$, the sigmoid we've been using all along.

Cross entropy carries over too. The loss is $-\log p_c$ for the correct class $c$. If the photo really shows a cat, it's $-\log 0.705 \approx 0.35$, and if it shows a rabbit, it's 3.35. Logistic regression with this setup is called **softmax regression** or multinomial logistic regression. Language models end in [the same function](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax), with one score for every token, or piece of text, they know.

Handwritten digits make a good test, because there are ten classes and no obvious single feature. scikit-learn includes 1,797 small ones, each an 8 by 8 grid of gray levels. We treated the 64 pixels as 64 features, so the model has 640 weights and 10 intercepts. Trained on 1,347 images with scikit-learn's default penalty, it read 436 of the other 450 correctly, which is 96.9%. Always guessing the most common digit would get about 10%.

Each digit has one weight per pixel, so we can arrange its weights as a picture.

![Pixel weights for each digit](/images/machine-learning-basics/18d-pixel-weights-for-each-digit.png)

Ink on a purple pixel raises the score for that digit, and ink on a red one lowers it. The middle of the 0 is red because a real zero has a hole there. Most of the others are harder to recognize. That's because the weights only need to pick out whatever separates one digit from the other nine.

Five of the 14 mistakes were eights, and three of those were read as ones. The model was at least less sure of itself when it was wrong. Its top probability was typically about 52% on the mistakes and 96% on the digits it got right.

Treating every pixel as a separate feature has a cost too. Shift a digit two pixels to the right and the ink lands on different weights, so the scores can change completely. It works here because the images are small and neatly centered.

<details class="cm-collapse" id="generalized-linear-models">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Generalized linear models</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Linear and logistic regression are two versions of one recipe, called a **generalized linear model**. You compute a linear score $z = w \cdot x + b$, pass it through a function that gives an average the label could really have, and choose a probability distribution for the labels around that average. Maximum likelihood then supplies the loss.

| Label | Average predicted from $z$ | Distribution | Model |
| --- | --- | --- | --- |
| Any amount | $z$ | Gaussian | Linear regression |
| Yes or no | $\sigma(z)$ | Bernoulli, a single coin flip | Logistic regression |
| A count | $e^z$ | Poisson | Poisson regression |

Counts are a good reason to know the recipe. The number of bikes rented in an hour can't be negative, though a plain line may well predict it. Since $e^z$ is always positive, Poisson regression avoids this. A weight of 0.1 then multiplies the expected count by $e^{0.1} \approx 1.11$, so each step up in that feature means about 11% more rentals.

The distribution is an assumption, and it can be a bad one. Poisson expects the variance of the counts to equal their average, and real counts are often much more spread out than that.

</details>

## Key takeaways

- Logistic regression computes a linear score and passes it through a sigmoid, so the output always lies between 0 and 1.
- Raising a feature by one multiplies the odds by $e^w$. How far the probability moves depends on where you start, and it moves most near 50%.
- Maximum likelihood picks the weights that make the observed labels most probable. Taking logs and flipping the sign turns this into cross entropy.
- Confident mistakes are very expensive under cross entropy. Its gradient is the error $p - y$ times the feature, which stays large while the model is badly wrong.
- The decision boundary is straight because the score is linear. You can move it after training by changing the threshold, trading misses for false alarms.
- Softmax gives every class its own score and turns the scores into probabilities that add up to 1.

Lowering the threshold in the cancer example traded 11 misses for 35 more false alarms. The next chapter is about measuring trades like that one and deciding which are worth making.
