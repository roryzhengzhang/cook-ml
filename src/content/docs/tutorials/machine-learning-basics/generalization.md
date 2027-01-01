---
title: "Generalization"
description: "Why a model that fits its training data can still fail on new cases, and how to choose one that won't: bias and variance, validation, ridge, lasso and data leakage."
sidebar:
  order: 4
  label: "Generalization"
lastUpdated: 2026-12-31
---

We train a model on data we already have, but we want it to do well on cases it hasn't seen. Doing well on new cases is called **generalization**, and training error can't tell us whether a model will manage it. If you give a model more freedom, its training error goes down or at worst stays the same, because it can still make every fit the simpler model could. Training error therefore always favors the most flexible model.

A model can fail to generalize by being too simple for the pattern, or by being so flexible that it learns the accidents of its training data as well as the pattern. Both failures show up as bad predictions, but the cures are different. A model that's too simple needs more flexibility or better features. One that's too flexible needs more data, or something to hold it back.

## Overfitting and underfitting

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#overfitting-and-underfitting" data-from="The line misses the afternoon peak" data-to="that won&#x27;t repeat in new data.">How can you tell whether a model is overfitting or underfitting?</p>
</aside>

Training data holds a pattern we'd like to learn mixed with randomness that won't repeat. A model only sees the sum of the two, so a flexible one can end up learning some of the randomness as well.

To watch this happen, we need a case where the right answer is known, so we made one up. Outdoor temperature on a spring day follows a smooth curve, lowest at 4:00 and highest at 16:00. We take one reading in the middle of each hour, each on a different random day, and some days are warmer than others. That moves a typical reading about 1.5 degrees away from the curve.

As the section on [nonlinear features](/tutorials/machine-learning-basics/linear-regression/#nonlinear-features) showed, a linear model can bend if we give it powers of a feature. The highest power we allow is called the **degree** of the polynomial. With degree $m$, the model is

$$
\hat{y} = b + w_1 x + w_2 x^2 + \dots + w_m x^m
$$

Degree 1 is a straight line. Each extra degree adds one more weight and lets the curve turn one more time. The figure below shows degrees 1, 4 and 12 fitted to the same 24 readings.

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

The line misses the afternoon peak because no line can rise and then fall. This is **underfitting**, which means the model is too simple to follow the pattern. Underfitting shows up even in the training error, which at 2.32 is well above the 1.5 degrees of noise in the readings.

Degree 12 has the opposite trouble. It bends toward individual readings and shoots off at both ends of the day, where there is nothing beyond the last reading to hold it down. Its training error is the best in the table, and it does worse than degree 2 on new readings. This is **overfitting**, which means the model has learned randomness in its training data that won't repeat in new data.

Degree 4 does best here. Its test error of 1.69 can't get much lower, because even the true curve would miss new readings by about 1.5.

<details class="cm-collapse" id="model-capacity-and-vc-dimension">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Model capacity and VC dimension</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The flexibility we've been talking about is often called **capacity**. Counting weights is a rough way to measure it, and the **VC dimension** is a more careful one for models that sort points into two classes. It's the largest number of points that can be arranged so that the model can match every possible labeling of them.

Put a few points on a plane and label each one plus or minus. Can some straight line separate the pluses from the minuses? With three points that aren't in a row, the answer is yes for all eight ways of labeling them. Four points always have at least one labeling that no line can handle. If they form a square, giving opposite corners the same label does it. So the VC dimension of lines in the plane is 3. For a linear classifier with $d$ features and an intercept, it's $d + 1$.

If a model can match any labeling of your training set, a perfect training score is no evidence that it has found a pattern. With high probability, and ignoring logarithmic factors, the gap between training and true error is at most on the order of $\sqrt{d_{\text{VC}} / n}$, where $d_{\text{VC}}$ is the VC dimension. More capacity allows a bigger gap and more data shrinks it. The guarantee is very loose, though. For large neural networks it often says nothing useful, even when they generalize well.

</details>

## Bias and variance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#bias-and-variance" data-from="A more flexible model usually has less bias" data-to="mostly a variance problem.">What is the bias-variance tradeoff?</p>
</aside>

Once we know a model predicts badly, we'd like to know why. A single fit can't tell us everything, because a different training set would have given a different model. We need to see what the same kind of model does over many training sets.

Since the data is made up, we can collect 24 new readings, fit the same model again, and keep going. Here are 25 rounds for three of the degrees.

![The same models refitted on 25 samples](/images/machine-learning-basics/18c-refitted-curves.png)

In the left panel, the lines barely move from one round to the next, and they all make the same mistake. **Bias** is the error that stays after you average the predictions over many training sets. At a given input it's $\mathbb{E}[\hat{y}] - f(x)$, where $\mathbb{E}[\hat{y}]$ is that average prediction and $f(x)$ is the true value. The line has bias because it can't follow the curve. A flexible model can have bias too if something holds it back, as we'll see with [ridge regression](#ridge-regression).

Nothing is holding degree 12 back, and it has almost no bias. Average its curves and you land very near the truth. Any single curve, though, can be far off, and a single curve is all you get in practice. The **variance** of a model measures how much its predictions move around from one training set to another. It's the same [variance](/tutorials/machine-learning-basics/probability-and-statistics/#variance-and-standard-deviation) as before, now measured on predictions, so at a given input it's $\mathbb{E}[(\hat{y} - \mathbb{E}[\hat{y}])^2]$.

A more flexible model usually has less bias and more variance. Underfitting is mostly a bias problem and overfitting is mostly a variance problem. For squared error, the two add up with the noise to give the average error on new data:

$$
\text{expected error} = \text{bias}^2 + \text{variance} + \text{noise}
$$

Nearest neighbors has the same trade-off. [One neighbor](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets) gives a jumpy prediction that depends on a single noisy label. If $k$ covers the whole training set, every new case gets the same average, which is steady but ignores the features.

With real data you can't draw fresh training sets at will, so these two are rarely measured directly. They still help you decide what to try next. Better features or a more flexible model can bring bias down. To reduce variance, you can collect more data or hold the model back.

Here is how to tell the two problems apart, and what to try for each.

| | Underfitting | Overfitting |
| --- | --- | --- |
| Training error | High | Low |
| Error on new data | High | Much higher than the training error |
| Main cause | Bias | Variance |
| What to try | Better features or a more flexible model | More data or a simpler model |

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
<p data-answer="/tutorials/machine-learning-basics/generalization/#learning-curves" data-from="When the two errors are already close together" data-to="what&#x27;s left may be noise.">When will collecting more data fail to improve a model?</p>
</aside>

Collecting more data is often slow and expensive, and it doesn't always help. It's worth checking first which kind of error you have.

A **learning curve** shows training and test error as the training set grows. You can make one from data you already have by training on larger and larger parts of it. The figure below does this for two of the temperature models, averaging 300 runs at each size to get smooth curves.

![Learning curves for a line and a degree-12 polynomial](/images/machine-learning-basics/18c-learning-curves.png)

For the line, the two errors sit together near 3 degrees from start to finish. Test error even comes out slightly lower, which is just the luck of which readings landed in our test set. Extra readings can't make a line bend. When the two errors are already close together, more rows of the same kind won't do much. A more flexible model or better features might. We know the line leaves room for improvement, because the noise is only about 1.5 degrees. In practice the noise level is unknown. If nothing you try brings the errors down, what's left may be noise.

Degree 12 starts with a wide gap, 0.98 in training against 2.33 on new readings. By 480 readings the errors are 1.48 and 1.57, and the wild curves are gone. Its training error went up along the way. With only 24 readings, the 13 weights can bend the curve toward many of the individual points. The same 13 weights can't bring the curve close to all 480 points, so the best fit follows the pattern the points share. Degree 12 was too flexible for 24 readings, but with 480 it's fine.

Real learning curves are bumpier than these. Look at whether the test error is still falling at the right-hand end. If it has been flat for a while, doubling the data probably won't help.

## Validation sets

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#validation-sets" data-from="the best score is usually also a lucky one" data-to="to score the winner.">Why do you need a validation set as well as a test set?</p>
</aside>

Building a model involves many choices, like the degree of a polynomial or the number of neighbors. Each one needs data the model wasn't trained on, because training error would always favor the most flexible option. The test set can't be used for this. If we pick the option that scores best on it, its score is no longer a fair estimate for new data, as we saw in the section on [training and test sets](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets).

The trouble is that the best score is usually also a lucky one. Imagine 20 models that only guess on a yes-or-no question, each scored on the same 100 examples. Each is really right 50% of the time. The best of the 20 will still score about 59% on average, just by chance.

So we split the data three ways. The training set fits the weights. A **validation set** is used to compare the candidates and pick one. The test set stays out of it until the choices are finished, and then it's used once, to score the winner. Something like 60%, 20% and 20% is common. With millions of examples the last two can be a much smaller share. People often retrain the winner on the training and validation data together before taking that final score.

A test set wears out if you keep going back to it. If you adjust the model after every disappointing score and test again, it has soon become a second validation set.

## Cross validation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#cross-validation" data-from="Each fold should stand in for the new cases" data-to="learn from the future.">When is a random split the wrong way to validate a model?</p>
</aside>

Holding data back hurts when there isn't much of it. The model trains on fewer examples, and a small validation set gives a shaky score.

**Cross validation** lets every example do both jobs at different times. Shuffle the data and cut it into $k$ equal parts, called **folds**. Train on all the folds but one, score the model on the one left out, and repeat until each fold has had its turn. Each candidate is then judged by the average of its $k$ scores. If $E_j$ is the error on fold $j$, that's

$$
\text{cross validation error} = \frac{1}{k} \sum_{j=1}^{k} E_j
$$

Here $k$ counts folds, not neighbors, and it's usually five or ten.

We made up 60 temperature readings at random times of day and compared six degrees. To see how shaky a single validation set is, we first split the readings at random a thousand times, training on 48 and validating on 12. Degree 6 won 490 of the splits, degree 8 won 282 and degree 4 won 141. Your pick would depend a lot on which split you happened to draw. Then we ran five-fold cross validation, which uses all 60 readings for both jobs, and got these average errors.

| Degree | 1 | 2 | 4 | 6 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- |
| Cross validation error | 2.91 | 2.63 | 2.13 | 1.82 | 2.50 | 10.36 |

Degree 10's average is ruined by one fold that scored 40.98. Its training readings happened to start after 2:00, and for a held-out reading just past midnight the curve predicted 144 degrees.

Degree 6 comes out lowest. On a large batch of new readings, though, degree 4 does slightly better, 1.60 against 1.75. Sixty readings weren't enough to settle it. Degree 6 had beaten degree 4 on four of the five folds and lost on the other, and with so few folds that's weak evidence. When two candidates are this hard to separate, the simpler one is a sensible pick.

Cross validation takes longer, since five folds mean five rounds of training for every candidate. You still need a separate test set as well, because the winning score was picked for being the best.

Each fold should stand in for the new cases you'll face later, and for some data a plain shuffle doesn't manage that. The figure below shows a plain shuffle on the left, and then folds that keep patients together and folds that follow time order.

![Three ways to form validation folds](/images/machine-learning-basics/18c-validation-folds.png)

In classification, a rare category can go missing from a fold. If 5 patients out of 100 have a disease, a random fold of 20 has almost a one in three chance of containing none of them. **Stratified** folds fix this by giving each fold the same share of every category.

Repeated measurements cause a problem that's easier to overlook. Several scans from one patient, for example, look alike, so with some in training and the rest in validation, the model can score well by recognizing the patient. A new patient won't give it that help. **Grouped** folds keep everything from one patient on the same side.

If the job is to predict next month from past months, the folds should work that way too. Train on the earlier part and validate on what came after. Shuffled folds would let the model learn from the future.

## Ridge regression

Lowering the degree of a polynomial is a blunt way to control a model. Often we'd rather keep every feature and just stop the model from leaning too hard on any of them.

Overfitted linear models tend to have enormous weights. In our degree-12 fit to 24 readings, with every power standardized, the largest weight is about 1,508 and another is about −1,401. The prediction adds up twelve terms, many of them in the hundreds, and at the training points they happen to cancel down to a sensible temperature. Elsewhere they may not, and past the first and last readings the curve shoots off.

**Ridge regression** discourages large weights. It adds a penalty to the squared error that [least squares](/tutorials/machine-learning-basics/linear-regression/#least-squares) already minimizes:

$$
L = \sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2 + \lambda \sum_{j=1}^{d} w_j^2
$$

The first sum is small when the model fits the data, and the second is small when the weights are. The number $\lambda$, which is zero or more, sets how much the second one counts. At zero we're back to least squares. As it grows, the weights as a group are pulled closer to zero and the model drifts toward predicting the mean for everyone. **Regularization** is the general name for limiting a model during training so that it overfits less, and adding a penalty is one way to do it.

Here is the degree-12 model again on the same 24 readings, with three settings of $\lambda$.

| $\lambda$ | Training error | Test error | Largest weight |
| --- | --- | --- | --- |
| 0 | 0.76 | 2.57 | 1,508 |
| 0.01 | 0.94 | 1.73 | 5.8 |
| 10 | 1.84 | 2.46 | 1.9 |

A tiny penalty gets rid of the wild weights, and test error falls almost to the level of degree 4. At 10 the penalty is too strong and the model underfits. It still has all the powers it needs to follow the curve, but using them costs too much. The penalty has given it bias. What we want is a little of that bias in return for a big cut in variance.

Scale the features before adding a penalty, because a weight's size depends on its feature's units. If you switch a length from meters to millimeters, its weight gets a thousand times smaller and the penalty hardly touches it. The intercept $b$ is left out of the penalty, since it only sets the overall level.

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

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#lasso" data-from="Ridge&#x27;s penalty is a smooth bowl" data-to="stays there.">Why does lasso set some weights to exactly zero while ridge doesn&#x27;t?</p>
</aside>

Ridge pulls weights toward zero but almost never leaves one at exactly zero. Sometimes we'd like the model to drop the features it can do without, so that it's easier to read and there's less to collect.

The **lasso** does that with a small change to the penalty. It adds up the absolute sizes of the weights where ridge adds up their squares:

$$
L = \sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2 + \lambda \sum_{j=1}^{d} |w_j|
$$

You'll also see the two called L1 (lasso) and L2 (ridge) penalties. They differ in what happens near zero. Ridge's penalty is a smooth bowl, flat at the bottom, so its push on a weight fades as the weight gets small. The lasso penalty has a sharp corner at zero and pushes just as hard on a tiny weight as on a big one. If the data's pull on a weight is weaker than that push, the weight goes all the way to zero and stays there.

![Ridge and lasso penalties on a weak weight](/images/machine-learning-basics/18c-ridge-and-lasso-on-one-weight.png)

The figure shows both penalties on a single weight, with $\lambda = 2$. The squared error alone is lowest at a weight of 0.5. Adding the ridge penalty moves the lowest point to 1/6, while the lasso penalty moves it all the way to the corner at zero.

To see this with more features, we used a small public dataset of 442 diabetes patients. It has ten measurements per patient, such as body mass index and blood pressure, and a label for how far the disease progressed in a year. We trained on 300 patients. With a fairly strong penalty, which we picked by hand to show the effect, lasso set five of the ten weights to zero. Its test error was 56.3, against 56.5 for plain least squares with all ten. Always guessing the average gives 72.3. Dropping half the measurements did no harm here, and it didn't really help either.

A zero doesn't prove that a feature is useless. When two features carry nearly the same information, lasso tends to keep one and drop the other, and a slightly different sample might flip the choice. **Elastic net** uses both penalties at once, so that related features are more likely to stay or go together.

## Hyperparameter search

We have to choose $\lambda$ somehow, and training error is no help, because it's always lowest when $\lambda$ is zero. Settings like this, which we fix before training, are called **hyperparameters**. Other examples are the degree of a polynomial and the $k$ in nearest neighbors. We compare them on validation data.

The simplest method is **grid search**. You list a few values for each hyperparameter and try every combination. For penalties, step by factors of ten, like 0.01, 0.1, 1 and 10, since going from 1 to 2 rarely matters while going from 0.01 to 1 might.

Grids get expensive fast. Five values each for four hyperparameters already make 625 combinations. They're also wasteful when only one setting really matters, since a three-by-three grid trains nine models but tests just three values of it. **Random search** draws each combination at random, so nine runs try nine different values. If you only want something in the best 5% of all combinations, 60 random tries will hit at least one about 95% of the time, because the chance that all 60 miss is $0.95^{60}$, or about 5%. If you searched the wrong range, though, even the best 5% may be poor.

For models trained by [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent), the number of steps is a hyperparameter too, and it can be tuned during a single run. With **early stopping**, you check the validation error as you go and keep the weights from the best point. Starting from zero, the weights need many steps to grow large, so stopping early holds them back in much the same way as ridge.

## Data leakage

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/generalization/#data-leakage" data-from="The rule that prevents this is to split first." data-to="redoing it in every round.">How do you prevent data leakage when preparing data?</p>
</aside>

Validation and test scores are only trustworthy if the model has learned nothing from the held-back data. **Data leakage** is when information gets into training that wouldn't be there at prediction time. It's easy to miss, because nothing crashes and the scores only look better.

Sometimes the leak is a column. Say a phone company wants to predict which customers are about to leave, and its table has a column for the date the account was closed. That date is filled in only for people who have already left. A model will find it at once and score almost perfectly, then be useless for current customers, whose date is always blank. For each column, ask when its value gets written down and whether that's before you need the prediction.

Leaks also come from preparing the data before splitting it. To standardize a feature you need its mean and standard deviation, and if you compute them on all the rows, the test rows have shaped the training data. Here the damage is usually small, but the same shortcut with a step that looks at the labels can make the score meaningless.

We made up 100 patients with 2,000 columns of pure random numbers and random yes-or-no labels, so there was nothing to learn. First we picked the 20 columns most related to the label using all the patients, and then ran five-fold cross validation with a nearest neighbor model. Averaged over 50 such datasets, it was right 79% of the time. With 2,000 columns, some match the labels by luck, and they match in the validation folds too because those patients helped pick them. When we picked the columns again inside each round, using only that round's training folds, accuracy came out at 48%, about what guessing gets.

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
