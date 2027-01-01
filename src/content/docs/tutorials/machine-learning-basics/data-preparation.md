---
title: "Data Preparation"
description: "How to turn a messy table into something a model can learn from: missing values, outliers, skewed features, categories with many values, class imbalance and preprocessing pipelines."
sidebar:
  order: 8
  label: "Data Preparation"
lastUpdated: 2026-12-31
---

Most models need a complete table of numbers, and real data rarely arrives that way. It has blanks, typing mistakes, numbers that mean "unknown", and a category column with four spellings of the same city. A model will either refuse to run on that or, worse, run and learn the wrong pattern from it.

Each repair also changes what the model learns. If you replace a blank with the average, you're telling the model that this person is average. Deleting a strange row means the model never finds out that such cases exist.

We'll go through the problems roughly in the order you meet them in a new table, and finish with how to apply all the repairs without letting the test data leak in.

## First checks

A model takes every number at face value, and many numbers in a table don't mean what they seem to. An hour spent looking before training can save days of wondering about odd results.

Start with what one row stands for. In a hospital table it might be a patient, a visit or a single blood test, and the answer decides how you [split the data](/tutorials/machine-learning-basics/generalization/#cross-validation). Look for rows that appear twice, because a copy in the training set and another in the test set gives the model an answer it has already seen.

Then look at each column by itself. The smallest and largest values catch a lot, such as an age of 999 or a temperature of −999. Numbers like these often mean "not recorded", and a model will treat them as a very old person or an impossibly cold day. If half the heights are around 1.75 and the other half around 175, two sources used different units. The most common values are worth a look too, since a spike at January 1, 1970 is usually a blank date that a computer filled in.

Finally, ask when each column gets filled in. A column completed only after the outcome is known can give the answer away, and it will still be empty when the model has to predict. This is [leakage](/tutorials/machine-learning-basics/generalization/#data-leakage), and no amount of cleaning will make such a column usable.

## Missing values

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#missing-values" data-from="Sometimes a value is lost by pure accident" data-to="how the data was collected.">Why does it matter how a value came to be missing?</p>
</aside>

Most models calculate with every cell, for example by multiplying it by a weight. A blank has no value to calculate with, so something has to go in the cell. What belongs there depends on why it's empty, and the table won't tell you that.

Sometimes a value is lost by pure accident, like a dropped test tube. The rows that are left are then a fair sample, just a smaller one. Whether a value is missing can also depend on something else you recorded. If younger customers skip a question more often and you know everyone's age, age can help fill in the gaps.

The awkward case is when the blank depends on the missing value itself. For example, people with high incomes may be less willing to write them down, so the largest values are the ones most likely to be gone. No calculation on the remaining column can show you this. You have to know something about how the data was collected.

The three cases have standard names, and the first two are easy to mix up.

| What the blank depends on | Name | Example |
| --- | --- | --- |
| Nothing, it's pure accident | Missing completely at random | A dropped test tube |
| Something else you recorded | Missing at random | Younger customers skip a question, and you know everyone's age |
| The missing value itself | Missing not at random | High earners leave the income question blank |

Filling in blanks is called **imputation**, and the simplest version puts in the mean or the median of the column. We made up 1,000 shop customers, about 28% of whom skipped the income question, mostly those who earn more.

![Incomes before and after filling the gaps](/images/machine-learning-basics/18l-mean-imputation.png)

The true average income is 60 thousand. Among the people who answered it's 54, so that is what all the blanks received, while the people who skipped the question really earn 75 on average. The filled column is also narrower than the truth, with a standard deviation of 10 where it should be 15, because hundreds of people now have exactly the same income.

Once a gap is filled, the model can't tell a real value from a filled one. A **missing indicator** keeps that information. It's an extra column that holds 1 where the value was missing and 0 elsewhere. A linear model can give that column its own weight and learn that people who skip the question behave differently. We predicted how much each customer spends, averaged over 50 made-up datasets.

| How blanks were handled | RMSE on new customers |
| --- | --- |
| Train on complete rows, then fill new blanks with the mean | 29.6 |
| Fill with the mean everywhere | 26.9 |
| Fill with the mean and add an indicator | 18.5 |
| Nothing missing, for comparison | 15.0 |

Deleting incomplete rows came last, though not for lack of data. That model does well on new customers who give their income. For the ones who don't, it plugs in 54 when they really earn about 75, and its predictions come out far too low.

The indicator helps because skipping the question says something about income. If the blanks were pure accident, it would add nothing.

You can also predict the missing value from the other columns, for example with the average of the [nearest neighbors](/tutorials/machine-learning-basics/learning-from-data/#nearest-neighbors). That gives better guesses when the columns are related. It still can't recover something that none of the other columns hint at.

For a category, the blank can simply be a category of its own, called "unknown".

## Outliers

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#outliers" data-from="The 400 inflates" data-to="they only depend on the order.">Why are quartiles safer than the standard deviation for finding outliers?</p>
</aside>

One wild number can pull a mean, a fitted line or a scale far away from where the rest of the data sits. The section on [residual analysis](/tutorials/machine-learning-basics/linear-regression/#residual-analysis) showed a mistyped rent doing that to a regression. To deal with such values you first have to find them, and the obvious method has a flaw.

That method computes the mean and the standard deviation and flags anything more than three standard deviations away. Take ten delivery times in minutes: 24, 26, 27, 29, 30, 31, 33, 35, 38 and 400. The last one is clearly strange, yet it's only 2.84 standard deviations from the mean. The 400 inflates the standard deviation from 4.5 to 117 and drags the mean from 30 to 67, so it no longer looks extreme. With ten values, nothing can ever be more than 2.85 standard deviations out, however extreme it is. That limit is for a standard deviation that divides by $n - 1$. NumPy divides by $n$ unless told otherwise, and then the limit is exactly 3.

Quartiles hold up better, because they only depend on the order. A quarter of the values lie below the first quartile and a quarter above the third. Making the 400 ten times larger wouldn't move them at all. The **interquartile range** is the distance between the two, so it measures how spread out the middle half of the values is. For our deliveries NumPy puts the quartiles at 27.5 and 34.5, which makes the range 7. A common rule flags anything more than 1.5 of these ranges beyond either quartile. With $Q_1$ and $Q_3$ for the quartiles and IQR for the interquartile range, the limits are

$$
Q_1 - 1.5 \times \text{IQR} \qquad \text{and} \qquad Q_3 + 1.5 \times \text{IQR}
$$

Here the limits are 17 and 45, and the 400 is caught easily.

Being flagged doesn't make a value wrong. It might be a typing mistake, which you correct or treat as missing. It might be a driver whose van broke down, and that really happens. In fraud or machine failures, the strange rows are the ones you're looking for.

If the extreme values are real but you don't want them to dominate, you have some choices. You can **clip** the column, so that everything above some limit is set to the limit. If they're in the label, you can train with absolute error, which doesn't square the large misses. The **Huber loss** is a compromise that squares small misses and grows only in a straight line for big ones. When you scale a feature, subtract the median and divide by the interquartile range, so that a few extreme values don't set the scale. And [trees](/tutorials/machine-learning-basics/trees-and-ensembles/#decision-trees) hardly notice outliers in a feature, since they only ask whether a value is above or below some point.

## Skewed features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#skewed-features" data-from="Any method that adds, multiplies or measures distance" data-to="how we think about such numbers.">When does it help to take the logarithm of a feature?</p>
</aside>

Many quantities have a long tail, such as incomes, city sizes, prices and follower counts. Most of the values are small, and a few are hundreds of times larger. Any method that adds, multiplies or measures distance gets most of its result from those few, and differences among the other values hardly count.

Here are 5,000 made-up accounts with a median of about 2,900 followers and a maximum near 108,000.

![A long-tailed feature and its logarithm](/images/machine-learning-basics/18l-log-transform.png)

On the original scale, 87% of the accounts sit in the lowest tenth of the range. After scaling by the range, a nearest neighbor model would see almost no difference between an account with 500 followers and one with 5,000. It's also not helpful to call the tail outliers. The quartile rule would flag 8% of these accounts, and there's nothing wrong with any of them.

Taking the logarithm turns equal ratios into equal distances. Going from 100 to 1,000 followers is now the same step as going from 1,000 to 10,000, which is often closer to how we think about such numbers. A weight in a linear model then describes what happens when the feature is multiplied by some amount, such as doubled, where before it described one more follower.

The logarithm of zero doesn't exist, so for counts people use $\log(1 + x)$. Negative values, such as an overdrawn bank balance, have no logarithm either. One way around that is to take the logarithm of the size of the number and put the minus sign back afterward, as in $-\log(1 + |x|)$. And a feature that already has a straight-line effect on the label is better left alone, since bending it makes the line fit worse.

## Categories with many values

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#categories-with-many-values" data-from="Each row&#x27;s own label is part" data-to="averages from the remaining ones.">How can target encoding leak the label, and how do you avoid it?</p>
</aside>

[One-hot encoding](/tutorials/machine-learning-basics/linear-regression/#categorical-features) gives each category a column, which works for five neighborhoods and becomes unwieldy for 20,000 postal codes. Most of those columns would be nearly empty. Merging rare codes into "other" throws away what we know about them.

**Target encoding** replaces each category with one number, the average label of its training rows, so a postal code becomes the average rent there. Thousands of columns shrink to one that still tells the model which areas are expensive.

Small categories need protection, because an average over two rows is mostly noise. The usual fix mixes it with the overall average $\bar{y}$.

$$
\text{encoding} = \frac{n_c\, \bar{y}_c + m\, \bar{y}}{n_c + m}
$$

Here $n_c$ is the number of rows in the category, $\bar{y}_c$ is their average, and $m$ sets how strongly the result is pulled toward the overall average. It works as if the category had $m$ extra rows, each with the label $\bar{y}$.

A category with only a few rows ends up close to the overall average. One with thousands of rows barely moves.

Smoothing doesn't fix a second problem. Each row's own label is part of the average that the row receives. In a code with only four rows, a quarter of the average comes from the row's own label, so the model is partly reading the answer. New rows don't come with that help.

We made up 2,000 rows with 500 random codes and random labels, so that the codes meant nothing.

![Target encoding on codes that mean nothing](/images/machine-learning-basics/18l-target-encoding-leak.png)

On the rows that supplied the averages, the feature looks useful, with an R² of 0.24. The line learned from those rows is far too steep for new ones, where it does worse than guessing the mean, at −0.32. These are averages over 50 such datasets. Smoothing with $m = 10$ wasn't enough, and still gave 0.22 and −0.20.

The repair is to compute each row's encoding from other rows. Split the training data into folds, and encode each fold with averages from the remaining ones. Then both scores came out at 0.00, which is the truth about random codes. New data is encoded with averages from the whole training set.

## Class imbalance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#class-imbalance" data-from="But the AUC hasn&#x27;t moved" data-to="moving the threshold does.">Do class weights make a classifier better at separating the classes?</p>
</aside>

When one class is rare, a classifier that says "no" to everyone can have excellent [accuracy](/tutorials/machine-learning-basics/evaluation-metrics/#accuracy-and-rare-events). People often conclude that the training data must be balanced first. That sometimes helps, but for logistic regression it mostly does the same job as lowering the threshold.

There are two common ways to do it. **Class weights** make each rare example count more in the loss. Each example's loss is multiplied by the weight of its class, so the total becomes $\sum_i w_{y^{(i)}} L^{(i)}$. **Resampling** changes the table itself, either by repeating rare rows, which is called oversampling, or by dropping common ones, which is undersampling.

We tried them with logistic regression on 20,000 made-up cases of which 2.2% were positive. The weight for a positive was 43.5, which gives both classes the same total weight.

| Training | Threshold | AUC | Recall | Precision | Average predicted probability |
| --- | --- | --- | --- | --- | --- |
| Plain | 0.5 | 0.88 | 6% | 59% | 2.3% |
| Weighted | 0.5 | 0.88 | 81% | 8% | 28.6% |
| Oversampled | 0.5 | 0.88 | 81% | 8% | 28.8% |
| Undersampled | 0.5 | 0.88 | 80% | 8% | 28.6% |
| Plain | 0.022 | 0.88 | 81% | 8% | 2.3% |

The threshold in the last row is 1 / (1 + 43.5), which the [cost formula](/tutorials/machine-learning-basics/evaluation-metrics/#threshold-selection) gives when a missed positive costs 43.5 times as much as a false alarm.

Recall jumps from 6% to 81%, which looks like a big improvement. But the AUC hasn't moved, so none of the methods got better at telling the classes apart. The last row reaches the same result by taking the plain model and lowering its threshold. These cases were generated from a logistic model, and then weighting multiplies the odds of every prediction by about 43.5, because each positive counts 43.5 times. That shifts cases across 0.5 just as moving the threshold does. When the model is only an approximation, the match is rougher.

![Predicted probabilities with and without weights](/images/machine-learning-basics/18l-class-weights-and-probabilities.png)

What did change is what the probabilities mean. The weighted model says 29% on average in a group where 2.2% are positive. If you need [calibrated](/tutorials/machine-learning-basics/evaluation-metrics/#calibration) probabilities, train without weights and [set the threshold from the costs](/tutorials/machine-learning-basics/evaluation-metrics/#threshold-selection). If you've already used a weight $w$, you can roughly undo it by dividing the odds by $w$.

Weights and resampling are still useful in some cases. Dropping common rows saves a lot of time when there are millions of them. Balancing can also help other kinds of model. In a decision tree, for example, it changes which questions the tree picks, and lowering the threshold afterward can't do that. Whichever you use, compare it with the plain model at a well-chosen threshold before you give it credit.

Resample only after splitting. Otherwise copies of the same row end up on both sides. With random labels and a nearest neighbor model, oversampling before cross validation gave a recall of 100% on the rare class. Done inside each round, it gave 5%, about what guessing gets. The validation data should keep its natural balance too. Precision depends on how common positives are, so a balanced set would make it look much better than it will be in real use.

## Preprocessing pipelines

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/data-preparation/#preprocessing-pipelines" data-from="When one team prepares the training data" data-to="This is called training-serving skew">What is training-serving skew?</p>
</aside>

Nearly every step in this chapter learned something from the data. The mean used for blanks, the clipping limits and the average rent of each postal code are all estimated, just like the weights of the model. They have to be treated the same way, which means learning them from the training rows and then applying them unchanged to everything else.

This is easy to get wrong when the steps are scattered over a notebook. A **pipeline** ties the preparation and the model together into one object. Fitting it runs each step on the training rows and remembers the numbers. Predicting applies those remembered numbers.

```python
import numpy as np

class FillAndScale:
    def fit(self, X):
        self.median = np.nanmedian(X, axis=0)
        filled = np.where(np.isnan(X), self.median, X)
        self.mean, self.std = filled.mean(axis=0), filled.std(axis=0)
        return self

    def transform(self, X):
        missing = np.isnan(X)
        filled = np.where(missing, self.median, X)
        return np.hstack([(filled - self.mean) / self.std, missing])

train = np.array([[20.0, 1.0], [30.0, np.nan], [40.0, 3.0]])
new = np.array([[np.nan, 5.0]])

print(FillAndScale().fit(train).transform(new).round(2))   # [[0.   3.67 1.   0.  ]]
```

The new row's blank is filled with 30, the median of the training rows, and its 5 is measured against the training mean and spread. The last two columns are the missing indicators. One new row has no useful median or spread of its own, so there is nothing else it could be compared with.

Put the whole pipeline inside [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation), so that every round learns its own fill values from its own training folds. Choices such as mean or median can then be compared like any other [hyperparameter](/tutorials/machine-learning-basics/generalization/#hyperparameter-search).

The same object should run after launch. When one team prepares the training data and another rewrites the steps for the live system, small differences creep in. One side might fill blanks with the median and the other with zero. Nothing crashes, but the model gets inputs unlike the ones it was trained on. This is called **training-serving skew**.

How much preparation you need also depends on the model. Anything built on distances or weighted sums wants scaled and complete columns. In a tree, each question only compares one feature with a cutoff, so scale and long tails make little difference. Some versions handle blanks by themselves.

## Key takeaways

- Look at the table first. Check what a row means, find duplicates, and look for numbers such as 999 that stand for "unknown".
- Blanks are often not accidental. A missing indicator lets the model use the fact that a value was missing.
- A large outlier inflates the standard deviation and can hide from rules based on it. Quartiles are safer. Find out what a strange value is before removing it.
- A logarithm suits quantities where ratios matter more than differences.
- Target encoding squeezes many categories into one column. Compute each row's value from other rows, and smooth the small categories.
- When logistic regression fits the data well, class weights act much like a lower threshold. They rarely improve the ranking, and they distort the probabilities.
- Every fill value, limit and average is learned from the training rows only and then reused as it is.

In the next chapter we go back to models. Logistic regression learned a boundary between classes, while naive Bayes starts by describing the classes themselves.
