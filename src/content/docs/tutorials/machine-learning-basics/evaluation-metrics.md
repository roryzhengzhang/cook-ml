---
title: "Evaluation Metrics"
description: "How to score a model: choosing a metric, confusion matrices, precision and recall, several classes, thresholds, ROC and precision-recall curves, calibration, percentage errors, quantiles and ranking."
sidebar:
  order: 6
  label: "Evaluation Metrics"
lastUpdated: 2026-12-31
---

A metric turns a pile of predictions into a number, and people act on that number. They pick one model over another, decide to launch, or send the team back to work. If the metric ignores something that matters, the winning model may be bad at it and nobody will notice.

Two classifiers can be right equally often and still be very different to live with. For example, one might raise alarms all day over nothing, while the other stays quiet and lets the serious cases through. Counting correct answers can't tell them apart, because it never looks at which answers were wrong.

Yes-or-no questions get the most space here, since most of the vocabulary comes from them. After that we'll look at amounts, where being off by ten can be harmless or expensive, and at search results, where only the top of the list gets read.

## Metric selection

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#metric-selection" data-from="Training needs a loss" data-to="don&#x27;t have to be the same.">Why don&#x27;t we train a classifier directly on accuracy?</p>
</aside>

No metric is best for every problem, because what counts as a good score depends on the decision it's used for. So it helps to ask first what someone will do with each prediction, and what it costs them when the prediction is wrong. You'll have to ask the people who will use the model, because the data won't tell you.

| What the prediction is for | Metrics that fit |
| --- | --- |
| Raising an alarm about something rare | Precision, recall, and a cost for each mistake |
| Feeding a probability into a later decision | Cross entropy, Brier score, calibration |
| Sorting cases before a cutoff is chosen | AUC, average precision |
| Estimating an amount | [MAE, RMSE, R²](/tutorials/machine-learning-basics/linear-regression/#regression-metrics), percentage errors |
| Promising a deadline or ordering stock | Quantile loss, coverage of an interval |
| Filling a page of search results | Precision at k, MRR, NDCG |

Most of these names are probably new. Each one is explained in its own section below, so for now just notice how much the right-hand column changes with the job.

Training needs a loss that changes smoothly as the weights move, so that gradient descent has a slope to follow. Metrics that count right and wrong answers, or look only at order, don't change that way. Nudge a weight slightly and usually no answer flips, so accuracy stays exactly where it was and its slope is zero. So we train on something smooth, such as cross entropy, and use the metric afterward to compare models. The number you minimize and the one you report don't have to be the same.

Pick one main metric before you start comparing. If five metrics count equally, almost every model is best at one of them and you can't say which model to choose. The other metrics can act as limits. For example, you might take the most accurate model among those that answer in under 50 milliseconds. Write down the [baseline](/tutorials/machine-learning-basics/learning-from-data/#baselines) score too, because a score means little until you know what a trivial method gets. For instance, even an accuracy of 90% is poor if giving the same answer every time already gets 95%.

## Accuracy and rare events

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#accuracy-and-rare-events" data-from="But the things we most want to detect" data-to="it never catches a thief.">Why is accuracy misleading when one class is rare?</p>
</aside>

The obvious way to score a classifier is **accuracy**, the share of its answers that are right. It works well enough when the categories are about the same size and every mistake hurts about the same. But the things we most want to detect are often rare, and then nearly all of the score comes from cases nobody was worried about.

Say a bank looks at 10,000 card payments and 50 of them are fraudulent. These numbers are made up, though real fraud is rare too. The laziest [baseline](/tutorials/machine-learning-basics/learning-from-data/#baselines) calls every payment fine. It's right 9,950 times, which is an accuracy of 99.5%, and it never catches a thief.

Now take a model that flags 100 payments, and 40 of them turn out to be fraud. It has made 60 false alarms and missed 10 frauds, so it's wrong 70 times and its accuracy is 99.3%. That's slightly worse than doing nothing. Yet most banks would happily take this model, since it stops 40 of the 50 frauds at the price of sixty needless phone calls.

Accuracy counts a missed fraud and a needless phone call as one mistake each. Before we can weigh them differently, we have to count them separately.

## The confusion matrix

Each answer from a yes-or-no classifier can be right or wrong in two ways, and keeping the four counts apart preserves what accuracy throws away. By convention, the category we're looking for is called **positive**, even when it's bad news, and the other one is called **negative**. Laid out in a table, the four counts are called a **confusion matrix**.

| | Predicted positive | Predicted negative |
| --- | --- | --- |
| **Actually positive** | True positive (TP) | False negative (FN) |
| **Actually negative** | False positive (FP) | True negative (TN) |

The names are easier to remember if you read them from the back. "Positive" or "negative" is what the model said, and "true" or "false" tells you whether it was right. So a false positive is a negative case that the model called positive, and a false negative is a positive case that it missed.

Accuracy is the two correct cells divided by everything.

$$
\text{accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
$$

For example, this is the confusion matrix for our fraud model. Fraud is the positive class, and ordinary payments are negative.

| | Flagged as fraud | Let through |
| --- | --- | --- |
| **Really fraud** | 40 true positives | 10 false negatives |
| **Really fine** | 60 false positives | 9,890 true negatives |

Its accuracy is $(40 + 9{,}890) / 10{,}000 = 99.3\%$. The table shows the problem. The 9,890 true negatives make up nearly the whole total, so accuracy stays high no matter how many of the 50 frauds the model catches.

Check the layout before reading anybody else's confusion matrix. Here the rows are the truth and the columns are the model's answers, which is also how scikit-learn does it. Plenty of books swap them.

The same table works with more than two categories. For handwritten digits, for example, it has ten rows and ten columns, and a large count in row 4, column 9 tells you that fours are being read as nines. That's far more helpful than hearing that 3% of the digits were wrong.

## Precision and recall

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#precision-and-recall" data-from="Either number is easy to push up" data-to="still going through.">What is the trade-off between precision and recall?</p>
</aside>

People usually have two questions about a detector. They want to know whether to believe an alarm, and they want to know how much gets past it. **Precision** deals with the first. It's the share of flagged cases that really are positive. **Recall** is the share of real positives that got flagged.

$$
\text{precision} = \frac{TP}{TP + FP} \qquad \text{recall} = \frac{TP}{TP + FN}
$$

The fraud model has a precision of $40/100$, or 40%, and a recall of $40/50$, or 80%. Neither one uses the 9,890 true negatives, so a huge pile of ordinary payments can't hide a bad result.

Either number is easy to push up if you ignore the other. For example, flag every payment and recall is 100%. Flag only the single most suspicious one and precision will probably be perfect, with almost all the fraud still going through. So report both, or fix one and compare models on the other, as in "the best recall we can get while at least half the alarms are real".

Sometimes you really do need one number, for example to sort a long list of models. The **F1 score** combines the two.

$$
F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

This kind of average, called a harmonic mean, stays close to the smaller of the two numbers, so a model can't get a high F1 by being good at only one of them. For example, a filter that calls every email spam has perfect recall, and if 10% of the mail is spam, its precision is 10%. The ordinary average of those is a respectable 55%. F1 is $2 \times 0.1 \times 1 / (0.1 + 1)$, about 18%, which is closer to how useful the filter is.

F1 treats precision and recall as equally important, and your problem may not. If you know what each mistake costs, you can compare models by their total cost instead. The section on [threshold selection](#threshold-selection) shows how.

If a model flags nothing at all, precision is zero divided by zero and has no value. Libraries usually report 0 with a warning.

## Several classes

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#several-classes" data-from="Macro F1 treats fraud" data-to="per-class numbers is better still.">When should you use macro F1 instead of micro F1?</p>
</aside>

Precision and recall are defined for one class at a time. With more categories, each one gets its own pair, and we need a way to sum them up without hiding a class that does badly.

Here is a made-up test of a model that sorts 1,000 support tickets into three queues.

| | Sent to billing | Sent to login | Sent to fraud |
| --- | --- | --- | --- |
| **Really billing** | 760 | 35 | 5 |
| **Really login** | 30 | 148 | 2 |
| **Really fraud** | 12 | 3 | 5 |

To score fraud, treat it as the positive class and lump the other two together as negative. The model sent 12 tickets to the fraud queue and 5 belonged there, so precision is about 42%. Of the 20 real fraud tickets it found 5, a recall of 25%. The same can be done for each queue.

| | Precision | Recall | F1 | Tickets |
| --- | --- | --- | --- | --- |
| Billing | 94.8% | 95.0% | 94.9% | 800 |
| Login | 79.6% | 82.2% | 80.9% | 180 |
| Fraud | 41.7% | 25.0% | 31.2% | 20 |

To describe the whole model, we have to average the three F1 scores. There are three common ways to do that, and they can give very different numbers.

| Average | How it works | Our model |
| --- | --- | --- |
| **Macro F1** | Every class counts the same | 69.0% |
| **Weighted F1** | Each class counts by its number of tickets | 91.1% |
| **Micro F1** | The counts of all classes are pooled first | 91.3% |

With $K$ classes and $n_c$ of the $n$ tickets in class $c$, the first two are

$$
\text{macro F1} = \frac{1}{K} \sum_{c=1}^{K} F_{1,c} \qquad \text{weighted F1} = \sum_{c=1}^{K} \frac{n_c}{n} \, F_{1,c}
$$

Micro F1 adds up the true positives, false positives and false negatives of all the classes and computes one F1 from the totals. When every ticket gets exactly one label, as here, it's the same as accuracy. Each misplaced ticket is one false positive for the queue it was sent to and one false negative for the queue it belonged in, so precision, recall and F1 all equal the share of tickets sent to the right place.

Macro F1 treats fraud as a third of the problem, so a weak class pulls it down hard. In the other two, the twenty fraud tickets hardly register. Neither view is wrong. If a missed fraud ticket is serious, the macro score is closer to what you care about, and the table of per-class numbers is better still.

A macro score can change a lot by chance when a class is tiny, because each case is a large share of that class. One more correct fraud ticket would raise that recall from 25% to 30%.

## Threshold selection

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#threshold-selection" data-from="The usual cutoff of 0.5 makes sense" data-to="These averages are called expected costs.">How should you choose a classification threshold?</p>
</aside>

A probability only becomes a decision when we pick a cutoff, and that choice trades one kind of mistake for the other. The section on [decision boundaries](/tutorials/machine-learning-basics/logistic-regression/#decision-boundaries) showed that the threshold can be moved. A lower one flags more cases, so recall can only go up or stay the same. Precision usually goes down, because the extra cases have lower scores and fewer of them are really positive.

The usual cutoff of 0.5 makes sense when both mistakes are equally bad. In disease screening, for example, they aren't. A false alarm means a second test and an anxious week. Missing a sick person can mean they go untreated until it's much harder to help.

If we can put a rough cost on each mistake, the cutoff follows. Let $C_{FP}$ be the cost of a false positive and $C_{FN}$ the cost of a false negative. For someone whose probability of being sick is $p$, flagging them is a mistake with probability $1 - p$, and letting them go is a mistake with probability $p$. The average costs of those two choices are $(1 - p)\,C_{FP}$ and $p\,C_{FN}$. These averages are called **expected costs**. Flagging is cheaper when $(1 - p)\,C_{FP} < p\,C_{FN}$, and solving for $p$ gives

$$
p > \frac{C_{FP}}{C_{FP} + C_{FN}}.
$$

Suppose we decide that missing a case is 20 times as bad as a false alarm. The cutoff is then $1/21$, or a bit under 5%. That sounds low, but it follows from the costs. Someone with a 10% chance of a serious disease should get the second test.

To see it work, we made up a screening of 10,000 people in which 1,000 are sick. A false alarm costs 1 unit and a missed case costs 20.

| Threshold | Missed cases | False alarms | Total cost | Accuracy |
| --- | --- | --- | --- | --- |
| 0.50 | 521 | 161 | 10,581 | 93.2% |
| 0.20 | 262 | 719 | 5,959 | 90.2% |
| 0.05 | 80 | 2,447 | 4,047 | 74.7% |

![Screening cost by threshold](/images/machine-learning-basics/18e-cost-by-threshold.png)

Accuracy gets worse down the table while the cost drops by more than half. In this sample the cheapest threshold is 0.055, close to the formula's 0.048, and the curve is nearly flat around there. You don't need the cost ratio to be exact. Being anywhere near it already beats 0.5 by a lot.

The formula relies on the probabilities being right, and ours are, because we built the data that way. With a real model, it's safer to also try a range of cutoffs and measure the cost of each. Do that on a [validation set](/tutorials/machine-learning-basics/generalization/#validation-sets). A threshold picked on the test set makes the test score look better than it should.

Costs aren't always what limits you, either. For example, if a clinic can only do 300 second tests a week, it will call the 300 people with the highest scores, whatever threshold that works out to.

## ROC curves

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#roc-curves" data-from="Pick one positive and one negative at random" data-to="a tie counting as half.">What does AUC measure?</p>
</aside>

Sometimes we have to compare models before anyone has settled on a threshold, or the threshold will change from one clinic to the next. Then it's useful to look at all of them together.

For each threshold, we track two rates. The **true positive rate** is recall under another name. The **false positive rate** is the share of negatives that got flagged.

$$
\text{false positive rate} = \frac{FP}{FP + TN}
$$

It's easy to confuse this with one minus precision. Both count false alarms, but precision compares them with everything flagged, while the false positive rate compares them with all the healthy people.

Slide the threshold down from 1 to 0 and both rates climb from 0 to 1. The path they trace is the **ROC curve**. The letters stand for receiver operating characteristic, a name left over from early radar work.

![Screening scores and their ROC curve](/images/machine-learning-basics/18e-scores-and-roc-curve.png)

A good model catches most of the sick people before it starts flagging many healthy ones, so its curve bends toward the top left corner. Scores handed out at random would flag both groups at the same rate and follow the diagonal. Going from a threshold of 0.2 to 0.05 raises recall from 74% to 92% here. It also raises the false positive rate from 8% to 27%.

The area under the curve, or **AUC**, sums up the whole thing in one number. It's 1 when every positive scores higher than every negative, and about 0.5 for random scores. It also has a simple meaning. Pick one positive and one negative at random, and the AUC is the probability that the model gives the positive the higher score, with a tie counting as half. Writing $s_+$ and $s_-$ for the two scores,

$$
\text{AUC} = P(s_+ > s_-) + \tfrac{1}{2} P(s_+ = s_-)
$$

With a short list you can check every pair. Say three spam emails score 0.9, 0.6 and 0.3, and four normal ones score 0.7, 0.4, 0.2 and 0.1. That makes 12 pairs. The 0.9 beats all four normal emails, the 0.6 beats three and the 0.3 beats two. Nine wins out of 12 is an AUC of 0.75.

AUC only looks at order. Squash every score into the range from 0.50 to 0.51 and it won't change, as long as the order survives. It also averages over thresholds you would never use. For example, if a clinic can't handle a false positive rate above 5%, a model with a lower AUC may be the better one in the part of the curve that matters.

## Precision-recall curves

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#precision-recall-curves" data-from="Recall is measured among the sick" data-to="a few true alarms get buried under them.">Why use a precision-recall curve instead of a ROC curve when positives are rare?</p>
</aside>

When positives are rare, a small false positive rate can still mean a flood of false alarms. The ROC curve doesn't show this, because each of its rates is worked out inside one group and neither knows how big the other group is.

We can see that by changing nothing except how common the disease is. We kept the 9,000 healthy people from our screening and only 91 of the sick ones, chosen at random. Now about 1% of the group is sick, and the model and its scores are the same as before.

![The same model with common and rare positives](/images/machine-learning-basics/18e-roc-and-precision-recall.png)

The two ROC curves almost coincide. At a threshold of 0.2, though, the original group had 738 true alarms and 719 false ones, a precision of about 51%. In the new group there are still 719 false alarms and just 63 true ones. Precision is down to 8%.

Recall is measured among the sick, and the false positive rate among the healthy, so making sick people rarer leaves both about where they were. Precision mixes the two groups. The healthy people produce as many false alarms as ever, and a few true alarms get buried under them.

The right-hand plot is a **precision-recall curve**. It uses the same sliding threshold and shows the precision you get at each level of recall. Random scores give a precision close to the share of positives, so the baseline is no longer a fixed 0.5. It's 10% for the first group and 1% for the second.

To get one number from this curve, people often use **average precision**. Walk down the list from the highest score, write down the precision each time you reach a real positive, and average what you wrote. In the list of seven emails from [ROC curves](#roc-curves), the spam sits at positions 1, 3 and 5. The precisions there are $1/1$, $2/3$ and $3/5$, which average to about 0.76.

Use this curve when positives are rare and someone has to act on each alarm. Just don't compare average precision across datasets with different shares of positives. Ours fell from 0.68 to 0.27 with the same model. And if you've balanced your test set by throwing away negatives, its precision will look much better than what you'll get in real use.

## Calibration

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#calibration" data-from="The two forecasters put the days in exactly the same order" data-to="you&#x27;d plan your week around the first">Can a model rank cases well and still give poor probabilities?</p>
</aside>

A model can put cases in the right order and still give probabilities that are far too high or too low. That's fine if all you need is the order. It's a problem once the numbers go into a decision, like the [cost formula](#threshold-selection), where 5% has to mean 5%.

Probabilities are **calibrated** when they match how often things happen. If $\hat{p}$ is the predicted probability, then for every value $p$ we want

$$
P(\text{yes} \mid \hat{p} = p) = p
$$

Among all the days when a forecaster said 30%, for example, it should have rained on about 30%. One rainy day can't show that a 30% forecast was wrong. You need a lot of days.

A **reliability diagram** does this check for the whole range. We group the forecasts into bins, such as 0 to 10% and 10 to 20%, and compare the average forecast in each bin with how often it rained. To try it, we simulated 5,000 days and two forecasters. One is careful, and the other takes the careful forecasts and pushes them toward 0 or 1.

![Reliability of two rain forecasters](/images/machine-learning-basics/18e-reliability-diagram.png)

The careful forecaster stays close to the diagonal. In the overconfident one's top bin, the average forecast was 96% and it rained on 82% of the days. Its near-certain dry days weren't so safe either. It said 2.5% on average in the lowest bin, and it rained on 17% of them.

The two forecasters put the days in exactly the same order, so they have the same AUC, 0.78. They even have the same accuracy at a threshold of 0.5, since pushing a forecast toward the ends never moves it across the middle. Neither number separates them, and still you'd plan your week around the first.

Two other scores do get worse when the probabilities are off, because they're computed from the probabilities themselves. One is [cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy). The other is the **Brier score**, which is the average squared gap between the probability and what happened, written as 1 or 0.

$$
\text{Brier score} = \frac{1}{n} \sum_{i=1}^{n} \left( \hat{p}^{(i)} - y^{(i)} \right)^2
$$

Lower is better. The careful forecaster gets 0.183, and the overconfident one gets 0.206. On the Brier score, both beat someone who says 38% every day, the overall share of rainy days in our data. That person scores 0.236.

Oddly, always saying 38% is calibrated. It's also useless for deciding when to carry an umbrella. Good forecasts need to be calibrated and also to differ from day to day.

A badly calibrated model can often be repaired without retraining it. **Platt scaling** takes the model's scores on held-out data and fits a one-feature logistic regression that turns them into better probabilities. It can't fix a poor ranking, because the new probabilities normally keep the cases in the same order. It can also go out of date. For example, if the disease becomes rarer, as in the section on [precision-recall curves](#precision-recall-curves), people who score 0.2 will be sick much less than 20% of the time.

## Percentage errors

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#percentage-errors" data-from="It breaks when a true value is zero" data-to="one that guesses low.">What are the problems with MAPE?</p>
</aside>

For predicted amounts, [MAE and RMSE](/tutorials/machine-learning-basics/linear-regression/#regression-metrics) are in the units of the label. That makes it hard to average over things of different sizes. For example, being off by 20 loaves is a bad day for a small bakery and nothing at all for a supermarket chain.

The **mean absolute percentage error**, or MAPE, divides each miss by the true value before averaging.

$$
\text{MAPE} = \frac{1}{n} \sum_i \frac{\left|y^{(i)} - \hat{y}^{(i)}\right|}{\left|y^{(i)}\right|}
$$

"We're off by 12% on average" is easy to say in a meeting, and that explains much of its popularity. It breaks when a true value is zero, and it becomes enormous when one is close to zero. For example, selling 1 loaf after predicting 10 is an error of 900%.

It also leans to one side. A guess that is too low can be off by at most 100%, since it can't go below zero loaves. A guess that is too high has no upper limit. So if you choose between models by MAPE, you'll tend to end up with one that guesses low.

To see how much, we made up 20,000 days of bakery sales with a median of 100 loaves and a mean of 120, and looked for the single guess that scores best.

![The best single guess under three metrics](/images/machine-learning-basics/18e-best-guess-by-metric.png)

RMSE picks the mean, 120, and MAE picks the median, 100. We saw the reason for those two when we compared [baselines](/tutorials/machine-learning-basics/learning-from-data/#baselines). MAPE picks 70, and a baker who followed it would run out of bread on 72% of days.

One alternative is to add up all the misses and divide by the total of the true values. This is called **weighted MAPE**, or WAPE.

$$
\text{WAPE} = \frac{\sum_i \left| y^{(i)} - \hat{y}^{(i)} \right|}{\sum_i \left| y^{(i)} \right|}
$$

It still reads as a percentage, single small values can't blow it up, and the best constant guess goes back to the median. The total of the true values is the same whatever we guess, so only the absolute errors matter, as with MAE.

## Quantile predictions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#quantile-predictions" data-from="tells each customer the median" data-to="nine times out of ten.">When would you predict a quantile instead of an average?</p>
</aside>

A single number for an amount hides how far off it might be, and some decisions depend on exactly that. If a shop tells each customer the median delivery time, for example, about half of the orders will arrive late. For a promise, you want a time that is long enough nine times out of ten.

That number is called the 90% **quantile**. The median is the 50% quantile. A model can be trained to predict any quantile $q$ by charging different prices for the two directions of error.

$$
L_q(y, \hat{y}) = \begin{cases} q\,(y - \hat{y}) & \text{if } y \ge \hat{y} \\ (1 - q)\,(\hat{y} - y) & \text{otherwise} \end{cases}
$$

This is the **quantile loss**, also known as pinball loss. For example, with $q = 0.9$, a delivery that takes 10 minutes longer than predicted costs 9, and one that is 10 minutes faster costs 1. The model can lower its bill by predicting longer times, until only about one delivery in ten is later than it said. At that point, adding a minute saves 0.9 on the one late delivery in ten and costs 0.1 on each of the other nine. The two cancel, so there's nothing left to gain. At $q = 0.5$ both directions cost the same and we're back to half the absolute error.

Two quantiles together give a range. A **prediction interval** is a range that should contain the true value with a chosen probability. For example, the 10% and the 90% quantiles mark a range that should hold about 80% of the cases. We fitted straight lines for three quantiles to 1,500 made-up deliveries.

![Delivery time quantiles by distance](/images/machine-learning-basics/18e-quantile-predictions.png)

At 2 km the range runs from 19 to 25 minutes, and at 9 km from 43 to 70. Long trips are harder to predict, and the interval says so. The upper part is also wider than the lower one, because a delivery can be very late but not very early.

An interval has two things to check. **Coverage** is the share of new cases that land inside. Ours holds 80.0% of 20,000 new deliveries, as it should. The other is width. For example, a range from 0 to 500 minutes has excellent coverage and helps nobody. Check coverage on separate groups too, because a good overall figure can hide a group that is often missed. For instance, a band with the same width everywhere, as wide as ours is on average, covers 99% of the trips under 3 km and only 64% of those over 8 km.

## Ranking metrics

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-metrics/#ranking-metrics" data-from="Search engines, shops and video sites" data-to="So ranking metrics take the position of each result into account.">Why does search need its own metrics?</p>
</aside>

Search engines, shops and video sites answer with an ordered list. Since most people only look at the top, a relevant page in tenth place is often as useless as if it weren't there. So ranking metrics take the position of each result into account.

The simplest one cuts the list off. **Precision at k** is the share of the first $k$ results that are relevant, and **recall at k** is the share of all relevant items that made it into the first $k$.

$$
\begin{aligned}
\text{precision@}k &= \frac{\text{relevant results in the first } k}{k} \\[6pt]
\text{recall@}k &= \frac{\text{relevant results in the first } k}{\text{all relevant items}}
\end{aligned}
$$

Recall at k suits a system whose results are passed on to a second, more careful model, because anything missed at this stage is gone for good.

Sometimes one good answer is all the user needs. Then we can look at the position of the first relevant result and take one over it. For example, if the first relevant results of three searches are in places 1, 3 and 2, the scores are 1, 1/3 and 1/2. Their average, about 0.61, is the **mean reciprocal rank**, or MRR. For $Q$ searches,

$$
\text{MRR} = \frac{1}{Q} \sum_{q=1}^{Q} \frac{1}{\text{rank of the first relevant result for search } q}
$$

Whatever comes after the first hit has no effect on it.

Precision at k, recall at k and MRR treat every result as either relevant or not. When some relevant pages are better than others, we need a metric that takes that into account. Suppose people have graded each page from 0 for useless to 3 for perfect. **Discounted cumulative gain**, or DCG, adds up the grades and shrinks each one according to its position $i$.

$$
\text{DCG@}k = \sum_{i=1}^{k} \frac{\text{grade}_i}{\log_2(i + 1)}
$$

The first grade counts in full, the second counts 63%, and the third counts half. The logarithm is a convention that falls off gently, and it isn't a measurement of how people read. Some versions put $2^{\text{grade}} - 1$ in the numerator instead of the grade, which makes perfect pages count for much more, so scores from two sources may not be comparable.

A search with many good pages can reach a higher DCG than one with few. To put them on the same scale, divide by the DCG of the best possible order of all the graded pages, including any the engine missed. The result is **NDCG**, where N stands for normalized.

$$
\text{NDCG@}k = \frac{\text{DCG@}k}{\text{DCG@}k \text{ of the best possible order}}
$$

It's 1 for a perfect order.

All of these are computed for each search and then averaged, which can hide bad results. For example, a thousand easy searches can hide fifty hopeless ones.

Relevance labels are never complete, either. Nobody can grade every page on the web, and ungraded pages are usually counted as irrelevant. A new engine that finds good pages nobody has graded yet will look worse than it is.

## Key takeaways

- Choose the metric from the decision it feeds and the cost of being wrong. Training can still use a smoother loss.
- Accuracy can look excellent when positives are rare, even for a model that never finds one. The confusion matrix shows which mistakes were made.
- Precision tells you how far to trust an alarm. To find out how many real cases slipped through, look at recall. With several classes, macro averages expose a weak small class and weighted ones hide it.
- The costs of the two mistakes should set the threshold. If missing a case is 20 times as bad as a false alarm, flag anyone above about 5%.
- AUC is the chance that a random positive outscores a random negative. A ROC curve barely changes when positives become rare, while precision can collapse.
- Calibrated probabilities match how often things happen. Good ranking doesn't guarantee that.
- MAPE rewards guessing low. Quantile loss lets you choose which direction to be careful in, and NDCG gives the top of a list the most weight.
