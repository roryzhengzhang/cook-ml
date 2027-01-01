---
title: "Generalization"
description: "Why a model that fits its training data can still fail on new cases, and how to choose one that won't: bias and variance, validation, ridge, lasso and data leakage."
sidebar:
  order: 3
  label: "Generalization"
lastUpdated: 2026-12-31
---

Give a model more freedom and its training error goes down, or at worst stays where it was, because the model can always ignore the extra freedom. That means training error will always favor the more flexible model and can't tell us when to stop.

What we care about is how the model does on cases it hasn't seen, which is called **generalization**. A model can fail at this by being too simple for the pattern, or by being so flexible that it learns the accidents of its training data as well as the pattern. Both failures show up as bad predictions, but the cures are different.

## Overfitting and underfitting

Training data holds a pattern we'd like to learn mixed with randomness that won't repeat. A model only sees the sum of the two, so a flexible one can end up learning some of the randomness as well.

To watch this happen, we need a case where the right answer is known, so we made one up. Outdoor temperature on a spring day follows a smooth curve, lowest at 4:00 and highest at 16:00. We take one reading in the middle of each hour, each on a different random day, and some days are warmer than others. That moves a typical reading about 1.5 degrees away from the curve.

As [the last chapter showed](/tutorials/machine-learning-basics/linear-regression/#nonlinear-features), a linear model can bend if we give it powers of a feature. The highest power we allow is called the **degree** of the polynomial. Degree 1 is a straight line. Each extra degree adds one more weight and lets the curve turn one more time.

![Polynomial fits to 24 temperature readings](/images/machine-learning-basics/18c-polynomial-fits.png)

We then checked every fit against 1,000 new readings from random times of day.

| Degree | Training error | Test error |
| --- | --- | --- |
| 1 | 2.32 | 2.95 |
| 2 | 1.99 | 2.51 |
| 4 | 0.99 | 1.69 |
| 8 | 0.95 | 1.72 |
| 12 | 0.76 | 2.57 |

These are [root mean squared errors](/tutorials/machine-learning-basics/linear-regression/#regression-metrics) in degrees Celsius. Training error falls all the way down the table. Test error drops and then climbs again.

The line misses the afternoon peak because no line can rise and then fall. That's **underfitting**. Here the training error already gives it away, because 2.32 is well above the 1.5 degrees of noise in the readings. Degree 12 has the opposite trouble. It bends toward individual readings and shoots off at both ends of the day, where there is nothing beyond the last reading to hold it down. Its training error is the best in the table, and it does worse than degree 2 on new readings. This is **overfitting**.

Degree 4 does best here. Its test error of 1.69 can't get much lower, because even the true curve would miss new readings by about 1.5.

<details class="cm-collapse" id="model-capacity-and-vc-dimension">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Model capacity and VC dimension</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The flexibility we've been talking about is often called **capacity**. Counting weights is a rough way to measure it, and the **VC dimension** is a more careful one for models that sort points into two classes.

Put a few points on a plane and label each one plus or minus. Can some straight line separate the pluses from the minuses? With three points that aren't in a row, the answer is yes for all eight ways of labeling them. Four points always have at least one labeling that no line can handle. If they form a square, giving opposite corners the same label does it. So the VC dimension of lines in the plane is 3, the largest number of points that can be arranged so that every labeling is possible. For a linear classifier with $d$ features and an intercept, it's $d + 1$.

If a model can match any labeling of your training set, a perfect training score is no evidence that it has found a pattern. With high probability, and ignoring logarithmic factors, the gap between training and true error is at most on the order of $\sqrt{d_{\text{VC}} / n}$, where $d_{\text{VC}}$ is the VC dimension. More capacity allows a bigger gap and more data shrinks it. The guarantee is very loose, though. For large neural networks it often says nothing useful, even when they generalize well.

</details>

## Bias and variance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#bias-and-variance" data-from="The lines barely move from one round" data-to="because a line can't follow the curve.">Why can a model that barely changes between training sets still be wrong?</p>
</aside>

Once we know a model predicts badly, we'd like to know why. A single fit hides part of the answer, because the training set itself was partly luck.

Since the data is made up, we can collect 24 new readings, fit the same model again, and keep going. Here are 25 rounds for three of the degrees.

![The same models refitted on 25 samples](/images/machine-learning-basics/18c-refitted-curves.png)

The lines barely move from one round to the next, and they all make the same mistake. An error that stays after you average over many training sets is called **bias**. Here it's there because a line can't follow the curve. A flexible model can have bias too if something holds it back, as we'll see with ridge.

Nothing is holding degree 12 back, and it has almost no bias. Average its curves and you land very near the truth. Any single curve, though, can be far off, and a single curve is all you get in practice. How much the predictions move around from one training set to another is the **variance** of the model.

A more flexible model usually has less bias and more variance. Underfitting is mostly a bias problem and overfitting is mostly a variance problem. Nearest neighbors has the same trade-off. [One neighbor](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets) gives a jumpy prediction that depends on a single noisy label. Averaging over everybody is steady, and it ignores the features.

With real data you can't draw fresh training sets at will, so these two are rarely measured directly. They still help you decide what to try next. Better features or a more flexible model can bring bias down. More data mostly helps with variance, and so does holding the model back.

<details class="cm-collapse" id="bias-and-variance-in-squared-error">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Bias and variance in squared error</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

For squared error, the split into bias and variance is exact. Suppose labels come from $y = f(x) + \varepsilon$, where $f$ is the true curve and $\varepsilon$ is noise with mean zero and variance $\sigma^2$. Train on a random training set, predict at a fixed $x$, and write $\mathbb{E}$ for the average over training sets and over the noise in the new label. Then

$$
\mathbb{E}\left[(y - \hat{y})^2\right] = \sigma^2 + \left(\mathbb{E}[\hat{y}] - f(x)\right)^2 + \mathbb{E}\left[(\hat{y} - \mathbb{E}[\hat{y}])^2\right]
$$

The terms are noise, squared bias and variance. To get there, write the error as $\varepsilon + (f(x) - \mathbb{E}[\hat{y}]) + (\mathbb{E}[\hat{y}] - \hat{y})$ and square it. The cross terms average to zero, because the noise and the last part both have mean zero and the new label's noise is independent of the training set.

Here are the terms for the temperature models, averaged over the day, from 2,000 training sets of 24 readings.

| Degree | Noise | Bias² | Variance | Total |
| --- | --- | --- | --- | --- |
| 2 | 2.25 | 3.99 | 0.29 | 6.53 |
| 4 | 2.25 | 0.09 | 0.48 | 2.82 |
| 8 | 2.25 | 0.00 | 1.01 | 3.26 |
| 12 | 2.25 | 0.00 | 4.42 | 6.67 |

Degrees 2 and 12 end up about equally bad, for opposite reasons. The noise is the same for everyone, and no model can remove it.

</details>

## Learning curves

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#learning-curves" data-from="When the two errors are already close together" data-to="what's left may be noise.">When will collecting more data fail to improve a model?</p>
</aside>

Collecting more data is often slow and expensive, and it doesn't always help. It's worth checking first which kind of error you have.

A **learning curve** shows training and test error as the training set grows. You can make one from data you already have by training on larger and larger parts of it. For the temperature models we averaged 300 runs at each size to get smooth curves.

![Learning curves for a line and a degree-12 polynomial](/images/machine-learning-basics/18c-learning-curves.png)

For the line, the two errors sit together near 3 degrees from start to finish. Test error even comes out slightly lower, which is just the luck of which readings landed in our test set. Extra readings can't make a line bend. When the two errors are already close together, more rows of the same kind won't do much. A more flexible model or better features might. We know the line leaves room for improvement, because the noise is only about 1.5 degrees. In practice the noise level is unknown. If nothing you try brings the errors down, what's left may be noise.

Degree 12 starts with a wide gap, 0.98 in training against 2.33 on new readings. By 480 readings the errors are 1.48 and 1.57, and the wild curves are gone. Its training error went up along the way. With only 24 readings, the 13 weights can bend the curve toward many of the individual points. They can't chase 480 points at once, so the curve has to settle for the pattern they share. Degree 12 was too flexible for 24 readings, but with 480 it's fine.

Real learning curves are bumpier than these. Look at whether the test error is still falling at the right-hand end. If it has been flat for a while, doubling the data probably won't help.

## Validation sets

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#validation-sets" data-from="picking the best score also picks the luckiest one" data-to="just by chance.">If 20 models are all guessing, why does the best one score above 50%?</p>
</aside>

Building a model involves many choices, like the degree of a polynomial or the number of neighbors. Each one needs data the model wasn't trained on, because training error would always vote for the most flexible option. The test set looks like the obvious place to turn, and [chapter 1 warned](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets) about exactly that.

The trouble is that picking the best score also picks the luckiest one. Imagine 20 models that only guess on a yes-or-no question, each scored on the same 100 examples. Each is really right 50% of the time. The best of the 20 will still score about 59% on average, just by chance.

So we split the data three ways. The training set fits the weights. A **validation set** is used to compare the candidates and pick one. The test set stays out of it until the choices are finished, and then it gives one honest score to the winner. Something like 60%, 20% and 20% is common. With millions of examples the last two can be a much smaller share. People often retrain the winner on the training and validation data together before taking that final score.

A test set wears out if you keep going back to it. If you adjust the model after every disappointing score and test again, it has soon become a second validation set.

## Cross validation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#cross-validation" data-from="Several scans from one patient look alike" data-to="on the same side.">What goes wrong when scans of the same patient land in both training and validation?</p>
</aside>

Holding data back hurts when there isn't much of it. The model trains on fewer examples, and a small validation set gives a shaky score.

**Cross validation** lets every example do both jobs at different times. Shuffle the data and cut it into $k$ equal parts, called **folds**. Train on all the folds but one, score the model on the one left out, and repeat until each fold has had its turn. Each candidate is then judged by the average of its $k$ scores. Here $k$ counts folds, not neighbors, and it's usually five or ten.

We made up 60 temperature readings at random times of day and compared six degrees. To see how shaky a single validation set is, we first split the readings at random a thousand times, training on 48 and validating on 12. Degree 6 won 490 of the splits, degree 8 won 282 and degree 4 won 141. Your pick would depend a lot on which split you happened to draw. Then we ran five-fold cross validation, which uses all 60 readings for both jobs, and got these average errors.

| Degree | 1 | 2 | 4 | 6 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Cross validation error | 2.91 | 2.63 | 2.13 | 1.82 | 2.50 | 10.36 |

Degree 10's average is ruined by one fold that scored 40.98. Its training readings happened to start after 2:00, and for a held-out reading just past midnight the curve predicted 144 degrees.

Degree 6 comes out lowest. On a large batch of new readings, though, degree 4 does slightly better, 1.60 against 1.75. Sixty readings weren't enough to settle it. Degree 6 had beaten degree 4 on four of the five folds and lost on the other, and with so few folds that's weak evidence. When two candidates are this hard to separate, the simpler one is a sensible pick.

The price is time, since five folds mean five rounds of training for every candidate. You still need a separate test set as well, because the winning score was picked for being the best.

Each fold should stand in for the new cases you'll face later, and for some data a plain shuffle doesn't manage that.

![Three ways to form validation folds](/images/machine-learning-basics/18c-validation-folds.png)

In classification, a rare category can go missing from a fold. If 5 patients out of 100 have a disease, a random fold of 20 has almost a one in three chance of containing none of them. **Stratified** folds fix this by giving each fold the same share of every category.

Repeated measurements are a sneakier problem. Several scans from one patient look alike, so with some in training and the rest in validation, the model can score well by recognizing the patient. A new patient won't give it that help. **Grouped** folds keep everything from one patient on the same side.

If the job is to predict next month from past months, the folds should work that way too. Train on the earlier part and validate on what came after. Shuffled folds would let the model learn from the future.

## Ridge regression

Lowering the degree of a polynomial is a blunt way to control a model. Often we'd rather keep every feature and just stop the model from leaning too hard on any of them.

Overfitted linear models tend to have enormous weights. In our degree-12 fit to 24 readings, with every power standardized, the largest weight is about 1,508 and another is about −1,401. The prediction adds up twelve terms, many of them in the hundreds, and at the training points they happen to cancel down to a sensible temperature. Elsewhere they may not, and past the first and last readings the curve shoots off.

**Ridge regression** makes large weights cost something. It adds a penalty to the squared error that [least squares](/tutorials/machine-learning-basics/linear-regression/#least-squares) already minimizes:

$$
L = \sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2 + \lambda \sum_{j=1}^{d} w_j^2
$$

The first sum wants to fit the data and the second wants small weights. The number $\lambda$, which is zero or more, sets how much the second one counts. At zero we're back to least squares. As it grows, the weights as a group are pulled closer to zero and the model drifts toward predicting the mean for everyone. Adding a cost like this to keep a model in check is called **regularization**.

Here is the degree-12 model again on the same 24 readings, with three settings of $\lambda$.

| $\lambda$ | Training error | Test error | Largest weight |
| --- | --- | --- | --- |
| 0 | 0.76 | 2.57 | 1,508 |
| 0.01 | 0.94 | 1.73 | 5.8 |
| 10 | 1.84 | 2.46 | 1.9 |

A tiny penalty gets rid of the wild weights, and test error falls almost to the level of degree 4. At 10 the penalty is too strong and the model underfits. It still has all the powers it needs to follow the curve, but using them costs too much. The penalty has given it bias. What we want is a little of that bias in return for a big cut in variance.

Scale the features before doing this. A weight's size depends on its feature's units. Switch a length from meters to millimeters and its weight gets a thousand times smaller, so the penalty would hardly touch it. The intercept $b$ is left out of the penalty, since it only sets the overall level.

Ridge has a formula much like [the normal equation](/tutorials/machine-learning-basics/linear-regression/#several-features). If we first subtract the mean from every column of $X$ and from the labels $y$, the best weights are

$$
w = (X^\top X + \lambda I)^{-1} X^\top y
$$

where $I$ is the identity matrix. The extra $\lambda I$ solves a second problem too. Least squares has no single answer when two columns carry the same information or when there are more features than examples. For any $\lambda$ above zero, the matrix can always be inverted and ridge gives one answer.

<details class="cm-collapse" id="double-descent">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Double descent</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Test error usually falls and then rises as a model gets more flexible. With very large models it can fall a second time.

We made up 40 training examples with ten inputs each and a noisy label. Each feature was a random weighted sum of the ten inputs, with negative values set to zero. We ran least squares on $p$ of these features and kept raising $p$. These are typical test errors over 200 repeats.

| Features $p$ | 20 | 40 | 80 | 1,000 |
| --- | --- | --- | --- | --- |
| Test error | 0.97 | 5.63 | 0.99 | 0.78 |

The worst point is at 40 features, where the model has just enough freedom to hit all 40 labels. Only one set of weights does it, and it usually has to be a wild one. With 1,000 features there are endless ways to hit every label, and the solver returns the one with the smallest weights. Those tend to be much tamer, so test error drops even though training error has been zero since 40.

This is called **double descent**. It helps explain why huge neural networks can fit their training data perfectly and still predict well. The peak depends on the noise and the method, though, and a well-chosen ridge penalty can flatten it.

</details>

## Lasso

Ridge pulls weights toward zero but almost never leaves one at exactly zero. Sometimes we'd like the model to drop the features it can do without, so that it's easier to read and there's less to collect.

The **lasso** does that with a small change to the penalty. It adds up the absolute sizes of the weights where ridge adds up their squares:

$$
L = \sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2 + \lambda \sum_{j=1}^{d} |w_j|
$$

You'll also see the two called L1 (lasso) and L2 (ridge) penalties. The difference comes down to what happens near zero. Ridge's penalty is a smooth bowl, flat at the bottom, so its push on a weight fades as the weight gets small. The lasso penalty has a sharp corner at zero and pushes just as hard on a tiny weight as on a big one. If the data's pull on a weight is weaker than that push, the weight goes all the way to zero and stays there.

![Ridge and lasso penalties on a weak weight](/images/machine-learning-basics/18c-ridge-and-lasso-on-one-weight.png)

Here the data alone would like a weight of 0.5, and $\lambda$ is 2. With ridge the lowest point of the total moves to 1/6. With lasso it lands exactly in the corner.

### Practice: Ridge and lasso on one weight

With only one weight, the two penalties can be compared directly. Take one training example with x = 1 and no intercept, so the prediction is just the weight w. Use $\lambda = 2$, and try a label of 3 first and then a label of 0.5.

<details class="cm-steps not-content" data-walkthrough="ridge-and-lasso-on-one-weight">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One strong weight and one weak one</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How two penalties treat the same weight.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>With a label of 3, the squared error is (w − 3)², which has slope 2(w − 3). On its own it is lowest at w = 3.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>Ridge adds 2w², whose slope is 4w. The total is lowest where 2(w − 3) + 4w = 0, which gives w = 1.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Lasso adds 2|w|, whose slope is 2 for any positive w. Solving 2(w − 3) + 2 = 0 gives w = 2.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>With a label of 0.5, ridge needs 2(w − 0.5) + 4w = 0, so w = 1/6 ≈ 0.17. The weight is small but still there.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>For lasso, the slope at a positive w is 2(w − 0.5) + 2 = 2w + 1, which is above zero, so moving left always helps. At a negative w the slope is 2(w − 0.5) − 2 = 2w − 3, which is below zero, so moving right helps. The lowest point is w = 0.</div></li>
</ol>
</details>

Ridge divided both weights by 3. Lasso took 1 off the strong weight and wiped out the weak one, which didn't have 1 to give.

For something more realistic, we used a small public dataset of 442 diabetes patients. It has ten measurements per patient, such as body mass index and blood pressure, and a label for how far the disease progressed in a year. We trained on 300 patients. With a fairly strong penalty, which we picked by hand to show the effect, lasso set five of the ten weights to zero. Its test error was 56.3, against 56.5 for plain least squares with all ten. Always guessing the average gives 72.3. Dropping half the measurements did no harm here, and it didn't really help either.

A zero doesn't prove that a feature is useless. When two features carry nearly the same information, lasso tends to keep one and drop the other, and a slightly different sample might flip the choice. **Elastic net** uses both penalties at once, so that related features are more likely to stay or go together.

## Hyperparameter search

Something has to choose $\lambda$, and the training data can't, because it would always ask for zero. Settings like this, which we fix before training, are called **hyperparameters**. We compare them on validation data.

The simplest search is to list a few values and try them all. For penalties, step by factors of ten, like 0.01, 0.1, 1 and 10, since going from 1 to 2 rarely matters while going from 0.01 to 1 might. With two hyperparameters you try every pair, which is called **grid search**.

Grids get expensive fast. Five values each for four hyperparameters already make 625 combinations. They're also wasteful when only one setting really matters, since a three-by-three grid trains nine models but tests just three values of it. **Random search** draws each combination at random, so nine runs try nine different values. If you only want something in the best 5% of all combinations, 60 random tries will hit at least one about 95% of the time. If you searched the wrong range, though, even the best 5% may be poor.

For models trained by [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent), the number of steps is a hyperparameter too, and it can be tuned during a single run. Starting from zero, the weights need many steps to grow large, so stopping early holds them back in much the same way as ridge. You check the validation error as you go and keep the weights from the best point, which is **early stopping**.

## Data leakage

All of this rests on the held-back data being truly unseen. **Data leakage** is when information gets into training that wouldn't be there at prediction time. It's easy to miss, because nothing crashes and the scores only look better.

Sometimes the leak is a column. Say a phone company wants to predict which customers are about to leave, and its table has a column for the date the account was closed. That date is filled in only for people who have already left. A model will find it at once and score almost perfectly, then be useless for current customers, whose date is always blank. For each column, ask when its value gets written down and whether that's before you need the prediction.

Leaks also come from preparing the data before splitting it. To standardize a feature you need its mean and standard deviation, and if you compute them on all the rows, the test rows have shaped the training data. Here the damage is usually small, but the same shortcut with a step that looks at the labels can be a disaster.

We made up 100 patients with 2,000 columns of pure random numbers and random yes-or-no labels, so there was nothing to learn. First we picked the 20 columns most related to the label using all the patients, and then ran five-fold cross validation with a nearest neighbor model. Averaged over 50 such datasets, it was right 79% of the time. When we picked the columns again inside each round, using only that round's training folds, accuracy came out at 48%, about what guessing gets.

The rule that prevents this is to split first. Anything computed from data, whether it's a mean, a list of columns or a value used to fill in blanks, is computed from the training part only and then applied unchanged to the rest. With cross validation, that means redoing it in every round. If a score still looks too good, check whether one feature is doing nearly all the work.

## Key takeaways

- Training error keeps falling as a model gets more flexible, so it can't tell you when to stop. Some gap between training error and error on new data is normal. When extra flexibility lowers the first and raises the second, the model is overfitting.
- Bias is the error that stays when you average over many training sets. It comes from a model that is too simple or held back too hard. Variance is how much a model's predictions change when the training set does.
- More data helps close a gap between training and test error. Once the two are close together, it won't do much.
- Choose between models on validation data or with cross validation, and save the test set for one final score. Folds should respect patients, time order and rare categories.
- A ridge penalty pulls the weights toward zero as a group but rarely removes any. Lasso's push doesn't fade near zero, so some weights end up at exactly zero. Scale the features before using either.
- Hyperparameters such as $\lambda$ are set before training and compared on validation data. Every extra candidate is another chance for a lucky score, so expect the winner's validation score to look a little too good.
- Split first, then compute everything else from the training part. Watch for columns that wouldn't exist yet when the prediction is needed.

So far our linear models have predicted amounts. For a yes-or-no question we'd rather have a probability, and the same weighted sum can give us one with a small addition.
