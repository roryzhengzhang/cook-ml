---
title: "Classification Metrics"
description: "How to judge a classifier: confusion matrices, precision and recall, thresholds, ROC and precision-recall curves, calibration, and confidence intervals."
sidebar:
  order: 5
  label: "Classification Metrics"
lastUpdated: 2026-12-31
---

Two classifiers can be right equally often and still be very different to live with. One might raise alarms all day over nothing, while the other stays quiet and lets the serious cases through. Counting correct answers can't tell them apart, because it never looks at which answers were wrong.

So we need measures that separate the kinds of mistakes. Which of them you care about depends on what each mistake costs, and you have to ask the people who will use the model about that, since the data won't tell you.

Logistic regression also gives us a probability before it gives an answer. That lets us ask whether the model puts cases in the right order and whether its probabilities can be taken at face value. At the end of the chapter we'll also check how much of a score is down to the particular examples that landed in the test set.

## Accuracy and rare events

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/classification-metrics/#accuracy-and-rare-events" data-from="That's slightly worse than doing nothing" data-to="sixty needless phone calls.">Can the less accurate of two models be the more useful one?</p>
</aside>

The obvious way to score a classifier is **accuracy**, the share of its answers that are right. It works well enough when the categories are about the same size and every mistake hurts about the same. But the things we most want to detect are often rare, and then nearly all of the score comes from cases nobody was worried about.

Say a bank looks at 10,000 card payments and 50 of them are fraudulent. These numbers are made up, though real fraud is rare too. The laziest [baseline](/tutorials/machine-learning-basics/learning-from-data/#baselines) calls every payment fine. It's right 9,950 times, which is an accuracy of 99.5%, and it never catches a thief.

Now take a model that flags 100 payments, and 40 of them turn out to be fraud. It has made 60 false alarms and missed 10 frauds, so it's wrong 70 times and its accuracy is 99.3%. That's slightly worse than doing nothing. Yet most banks would happily take this model, since it stops 40 of the 50 frauds at the price of sixty needless phone calls.

Accuracy counts a missed fraud and a needless phone call as one mistake each. Before we can weigh them differently, we have to count them separately.

## The confusion matrix

Each answer from a yes-or-no classifier can be right or wrong in two ways, and keeping the four counts apart preserves what accuracy throws away. By convention, the category we're looking for is called **positive**, even when it's bad news. Fraud is the positive class here, and ordinary payments are negative.

Laid out in a table, the four counts are called a **confusion matrix**. This is the one for our fraud model.

| | Flagged as fraud | Let through |
| --- | --- | --- |
| **Really fraud** | 40 true positives | 10 false negatives |
| **Really fine** | 60 false positives | 9,890 true negatives |

The names are easier to remember if you read them from the back. "Positive" or "negative" is what the model said, and "true" or "false" tells you whether it was right. A false negative is a payment the model called fine when it wasn't. In formulas the four are shortened to TP, FN, FP and TN.

Accuracy is the two correct cells divided by everything, or $(40 + 9890) / 10000$. You can see the problem from the table, because the 9,890 swamps the other three numbers.

Check the layout before reading anybody else's confusion matrix. Here the rows are the truth and the columns are the model's answers, which is also how scikit-learn does it. Plenty of books swap them.

The same table works with more than two categories. For handwritten digits it has ten rows and ten columns, and a large count in row 4, column 9 tells you that fours are being read as nines. That's far more helpful than hearing that 3% of the digits were wrong.

## Precision and recall

People usually have two questions about a detector. They want to know whether to believe an alarm, and they want to know how much gets past it. **Precision** deals with the first. It's the share of flagged cases that really are positive. **Recall** is the share of real positives that got flagged.

$$
\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN}
$$

The fraud model has a precision of $40/100$, or 40%, and a recall of $40/50$, or 80%. Neither one uses the 9,890 true negatives, so a huge pile of ordinary payments can't hide a bad result.

Either number is easy to push up if you ignore the other. Flag every payment and recall is 100%. Flag only the single most suspicious one and precision will probably be perfect, with almost all the fraud still going through. So report both, or fix one and compare models on the other, as in "the best recall we can get while at least half the alarms are real".

Sometimes you really do need one number, for example to sort a long list of models. The **F1 score** combines the two.

$$
F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

This kind of average, called a harmonic mean, stays close to the smaller of the two numbers. A filter that calls every email spam has perfect recall, and if 10% of the mail is spam, its precision is 10%. The ordinary average of those is a respectable 55%. F1 comes out at about 18%, which is closer to how useful the filter is.

F1 treats precision and recall as equally important, and your problem may not. If you know what the mistakes cost, use the costs. With several categories, people often compute F1 for each one and take the plain average, called **macro F1**. A tiny category then counts as much as a huge one.

### Practice: 1,000 emails, 100 of them spam

All of these measures come from the same four counts, and it helps to fill in the counts once by hand. A spam filter goes through 1,000 emails, of which 100 are spam. It flags 120 emails, and 80 of those really are spam.

<details class="cm-steps not-content" data-walkthrough="metrics-for-a-spam-filter">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Metrics for a spam filter</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How four counts turn into accuracy, precision, recall and F1.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The filter flagged 120 emails and 80 were spam, so there are 80 true positives and 120 − 80 = 40 false positives.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>There were 100 spam emails in total, which leaves 100 − 80 = 20 false negatives. The other 1,000 − 80 − 40 − 20 = 860 emails are true negatives.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Precision is 80 / 120 ≈ 66.7%, and recall is 80 / 100 = 80%.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Accuracy is (80 + 860) / 1,000 = 94%. A filter that flags nothing would get 90%.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>F1 is 2 × 0.667 × 0.8 / (0.667 + 0.8) ≈ 72.7%.</div></li>
</ol>
</details>

An accuracy of 94% hides the fact that one flagged email in three was legitimate. Anyone who has lost a job offer to the spam folder would want to hear about that.

If a model flags nothing at all, precision is zero divided by zero and has no value. Libraries usually report 0 with a warning.

## Threshold selection

A probability only becomes a decision when we pick a cutoff, and that choice trades one kind of mistake for the other. We saw that the [threshold can be moved](/tutorials/machine-learning-basics/logistic-regression/#decision-boundaries). A lower one flags more cases, so recall can only go up or stay the same, and the extra alarms usually bring precision down.

The usual cutoff of 0.5 makes sense when both mistakes are equally bad. In disease screening they aren't. A false alarm means a second test and an anxious week. Missing a sick person can mean they go untreated until it's much harder to help.

If we can put a rough cost on each mistake, the cutoff follows. Let $C_{FP}$ be the cost of a false positive and $C_{FN}$ the cost of a false negative. For someone whose probability of being sick is $p$, flagging them is a mistake with probability $1 - p$, and letting them go is a mistake with probability $p$. The average costs of those two choices are $(1 - p)\,C_{FP}$ and $p\,C_{FN}$. These averages are called **expected costs**. Flagging is cheaper when $(1 - p)\,C_{FP} < p\,C_{FN}$, and solving for $p$ gives

$$
p > \frac{C_{FP}}{C_{FP} + C_{FN}}.
$$

Suppose we decide that missing a case is 20 times as bad as a false alarm. The cutoff is then $1/21$, or a bit under 5%. It sounds absurdly low until you think about the costs. Someone with a 10% chance of a serious disease should get the second test.

To see it work, we made up a screening of 10,000 people in which 1,000 are sick. A false alarm costs 1 unit and a missed case costs 20.

| Threshold | Missed cases | False alarms | Total cost | Accuracy |
| --- | --- | --- | --- | --- |
| 0.50 | 521 | 161 | 10,581 | 93.2% |
| 0.20 | 262 | 719 | 5,959 | 90.2% |
| 0.05 | 80 | 2,447 | 4,047 | 74.7% |

![Screening cost by threshold](/images/machine-learning-basics/18e-cost-by-threshold.png)

Accuracy gets worse down the table while the cost drops by more than half. In this sample the cheapest threshold is 0.055, close to the formula's 0.048, and the curve is nearly flat around there. You don't need the cost ratio to be exact. Being anywhere near it already beats 0.5 by a lot.

The formula relies on the probabilities being right, and ours are, because we built the data that way. With a real model, it's safer to also try a range of cutoffs and measure the cost of each. Do that on a [validation set](/tutorials/machine-learning-basics/generalization/#validation-sets). A threshold picked on the test set makes the test score look better than it should.

Costs aren't always what limits you, either. If a clinic can only do 300 second tests a week, it will call the 300 people with the highest scores, whatever threshold that works out to.

## ROC curves

Sometimes we have to compare models before anyone has settled on a threshold, or the threshold will change from one clinic to the next. Then it's useful to look at all of them together.

For each threshold, we track two rates. The **true positive rate** is recall under another name. The **false positive rate** is the share of negatives that got flagged.

$$
\text{false positive rate} = \frac{FP}{FP + TN}
$$

It's easy to confuse this with one minus precision. Both count false alarms, but precision compares them with everything flagged, while the false positive rate compares them with all the healthy people.

Slide the threshold down from 1 to 0 and both rates climb from 0 to 1. The path they trace is the **ROC curve**. The letters stand for receiver operating characteristic, a name left over from early radar work.

![Screening scores and their ROC curve](/images/machine-learning-basics/18e-scores-and-roc-curve.png)

A good model catches most of the sick people before it starts flagging many healthy ones, so its curve bends toward the top left corner. Scores handed out at random would flag both groups at the same rate and follow the diagonal. Going from a threshold of 0.2 to 0.05 raises recall from 74% to 92% here. It also raises the false positive rate from 8% to 27%.

The area under the curve, or **AUC**, sums up the whole thing in one number. It's 1 for perfect ordering and about 0.5 for random scores. It also has a meaning you can say out loud. Pick one positive and one negative at random, and the AUC is the probability that the model gives the positive the higher score, with a tie counting as half.

With a short list you can check every pair. Say three spam emails score 0.9, 0.6 and 0.3, and four normal ones score 0.7, 0.4, 0.2 and 0.1. That makes 12 pairs. The 0.9 beats all four normal emails, the 0.6 beats three and the 0.3 beats two. Nine wins out of 12 is an AUC of 0.75.

Comparing all pairs gets expensive with a lot of data. Libraries sort the scores and get the same answer much faster.

AUC only looks at order. Squash every score into the range from 0.50 to 0.51 and it won't change, as long as the order survives. It also averages over thresholds you would never use. If a clinic can't handle a false positive rate above 5%, a model with a lower AUC may be the better one in the part of the curve that matters.

## Precision-recall curves

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/classification-metrics/#precision-recall-curves" data-from="Recall is measured among the sick" data-to="a few true alarms get buried under them.">How can a model keep the same ROC curve and lose most of its precision?</p>
</aside>

When positives are rare, a small false positive rate can still mean a flood of false alarms. The ROC curve doesn't show this, because each of its rates is worked out inside one group and neither knows how big the other group is.

We can see that by changing nothing except how common the disease is. We kept the 9,000 healthy people from our screening and only 91 of the sick ones, chosen at random. Now about 1% of the group is sick, and the model and its scores are the same as before.

![The same model with common and rare positives](/images/machine-learning-basics/18e-roc-and-precision-recall.png)

The two ROC curves almost coincide. At a threshold of 0.2, though, the original group had 738 true alarms and 719 false ones, a precision of about 51%. In the new group there are still 719 false alarms and just 63 true ones. Precision is down to 8%.

Recall is measured among the sick, and the false positive rate among the healthy, so making sick people rarer leaves both about where they were. Precision mixes the two groups. The healthy people produce as many false alarms as ever, and a few true alarms get buried under them.

The right-hand plot is a **precision-recall curve**. It uses the same sliding threshold and shows the precision you get at each level of recall. Random scores give a precision close to the share of positives, so the baseline is no longer a fixed 0.5. It's 10% for the first group and 1% for the second.

To get one number from this curve, people often use **average precision**. Walk down the list from the highest score, write down the precision each time you reach a real positive, and average what you wrote. In our list of seven emails, the spam sits at positions 1, 3 and 5. The precisions there are $1/1$, $2/3$ and $3/5$, which average to about 0.76.

Use this curve when positives are rare and someone has to act on each alarm. Just don't compare average precision across datasets with different shares of positives. Ours fell from 0.68 to 0.27 with the same model. And if you've balanced your test set by throwing away negatives, its precision will look much better than what you'll get in real use.

## Calibration

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/classification-metrics/#calibration" data-from="The two forecasters put the days in exactly the same order" data-to="you'd plan your week around the first">Can two models have the same AUC when only one of them gives believable probabilities?</p>
</aside>

A model can rank cases well and still give probabilities that mean very little. That's fine if all you need is the order. It's a problem once the numbers go into a decision, like the cost formula above, where 5% has to mean 5%.

Probabilities are **calibrated** when they match how often things happen. Collect all the days when a forecaster said 30%, and it should have rained on about 30% of them. One rainy day can't show that a 30% forecast was wrong. You need a lot of days.

A **reliability diagram** does this check for the whole range. We group the forecasts into bins, such as 0 to 10% and 10 to 20%, and compare the average forecast in each bin with how often it rained. To try it, we simulated 5,000 days and two forecasters. One is careful. The other takes the careful forecasts and pushes them toward 0 or 1.

![Reliability of two rain forecasters](/images/machine-learning-basics/18e-reliability-diagram.png)

The careful forecaster stays close to the diagonal. In the overconfident one's top bin, the average forecast was 96% and it rained on 82% of the days. Its near-certain dry days weren't so safe either. It said 2.5% on average in the lowest bin, and it rained on 17% of them.

The two forecasters put the days in exactly the same order, so they have the same AUC, 0.78. They even have the same accuracy at a threshold of 0.5, since pushing a forecast toward the ends never moves it across the middle. Neither number separates them, and still you'd plan your week around the first.

Two scores do react to this. One is [cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy). The other is the **Brier score**, which is the average squared gap between the probability and what happened, written as 1 or 0. Lower is better. The careful forecaster gets 0.183, and the overconfident one gets 0.206. Both beat someone who says 38% every day, the overall share of rainy days in our data. That person scores 0.236.

Oddly, always saying 38% is calibrated. It's also useless for deciding when to carry an umbrella. Good forecasts need to be calibrated and also to differ from day to day.

A badly calibrated model can often be repaired without retraining it. **Platt scaling** takes the model's scores on held-out data and fits a one-feature logistic regression that turns them into better probabilities. It can't fix a poor ranking, and it can go out of date. If the disease becomes rarer, as in the last section, people who score 0.2 will be sick much less than 20% of the time.

## Bootstrap confidence intervals

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/classification-metrics/#bootstrap-confidence-intervals" data-from="An unusually hard resample tends to pull both models down together" data-to="the interval for the difference stays above zero">Two models have overlapping confidence intervals. Could one of them still be clearly ahead?</p>
</aside>

Every score in this chapter was measured on a limited number of examples, and a different test set would have given a slightly different score. Before celebrating a two-point improvement, we should know how much the score moves around by luck.

The direct way would be to collect many test sets and look at the spread. We rarely can. The **bootstrap** makes do with the one we have. It draws rows from the test set at random, putting each row back after it's drawn, until the new set is as large as the original. Some rows appear twice or more, and about a third don't appear at all. We compute the score on this resample, then repeat the process thousands of times.

Cutting off the lowest 2.5% and the highest 2.5% of those scores leaves a range called a **95% confidence interval**. The 95% describes the procedure. If we could repeat the whole study with fresh test sets, about 95 in 100 of the intervals we built would contain the model's true score. For small test sets it can fall somewhat short of that.

Comparing two models takes one more bit of care. Suppose two spam filters are tested on the same 500 emails, with made-up results. Filter A gets 440 right, or 88.0%, and its interval runs from 85.0% to 90.8%. Filter B gets 454 right, or 90.8%, with an interval from 88.2% to 93.2%. The intervals overlap, and it's tempting to call it a tie.

But both filters read the same emails. They were both right on 436 and both wrong on 42. They disagree on just 22 emails, and B wins 18 of those. So we draw one set of rows, score both filters on it, and write down the difference.

```python
import numpy as np

# 1 means the filter was right. Both right, only B, only A, both wrong.
groups = [436, 18, 4, 42]
a_right = np.repeat([1, 0, 1, 0], groups)
b_right = np.repeat([1, 1, 0, 0], groups)

rng = np.random.default_rng(0)
rows = rng.integers(0, 500, size=(10_000, 500))     # one resample per line
difference = b_right[rows].mean(axis=1) - a_right[rows].mean(axis=1)

print(np.mean(b_right - a_right))                   # 0.028
print(np.percentile(difference, [2.5, 97.5]))       # about 0.010 and 0.046
```

![Bootstrap accuracy of two spam filters](/images/machine-learning-basics/18e-bootstrap-comparison.png)

An unusually hard resample tends to pull both models down together, and the subtraction cancels that shared luck. B is ahead by 2.8 points, and the interval for the difference stays above zero, from 1.0 to 4.6 points. That's decent evidence that B is better on email like this. Whether one point would be worth switching for is a separate question.

The same loop works for recall, F1 or AUC, which is why the bootstrap is so handy. It has blind spots, though. It can't know about kinds of email missing from the test set. If several rows come from the same person, draw whole people, for the reason we kept them together in [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation). The interval also says nothing about how much the model would change if you trained it again on other data. And with only five positives in the test set, a recall estimate is shaky however many times you resample them.

## Key takeaways

- Accuracy can look excellent when positives are rare, even for a model that never finds one. Look at the confusion matrix to see which mistakes were made.
- Precision tells you how far to trust an alarm. To find out how many real cases slipped through, look at recall.
- The costs of the two mistakes should set the threshold. If missing a case is 20 times as bad as a false alarm, flag anyone above about 5%.
- AUC is the chance that a random positive outscores a random negative. It ignores how large the scores are.
- A ROC curve barely changes when positives become rare, while precision can collapse. Check precision at a realistic share of positives.
- Calibrated probabilities match how often things happen. Good ranking doesn't guarantee that.
- Resampling the test set shows how much a score could move by luck. Score both models on the same resamples when you compare them.

Logistic regression gave us probabilities by learning a boundary between two classes. Chapter 6 starts from the classes themselves and uses Bayes' rule to get a probability out of what each one usually looks like.
