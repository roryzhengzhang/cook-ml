---
title: "Evaluation in Practice"
description: "What to do with a score once you have it: confidence intervals, error analysis, performance by group, A/B tests, and models that go stale after launch."
sidebar:
  order: 7
  label: "Evaluation in Practice"
lastUpdated: 2026-12-31
---

A good test score doesn't guarantee that a model will help once people start using it. The score sums up hundreds or thousands of predictions in one number. It doesn't say how much of the result was luck, what the mistakes have in common, or whether they all fall on the same group of people.

The score also describes the past. The test set was collected before launch, from a world in which the model didn't exist yet. Once the model is in use, people react to it. Spammers, for example, change their wording to get past a new filter. Over time, the cases the model sees stop looking like the ones it learned from.

## Bootstrap confidence intervals

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-in-practice/#bootstrap-confidence-intervals" data-from="So we draw one set of rows" data-to="the interval for the difference stays above zero">How do you decide whether one model is really better than another?</p>
</aside>

Every score is measured on a limited number of examples, and a different test set would have given a slightly different score. Before celebrating a two-point improvement, we should know how much the score moves around by luck.

The direct way would be to collect many test sets and look at the spread. That's rarely possible. The **bootstrap** imitates it using only the test set we have, which is our best picture of what other test sets would contain. It draws rows from the test set at random, putting each row back after it's drawn, until the new set is as large as the original. Because rows are put back, some appear twice or more and about a third don't appear at all, so each new set is a little different. We compute the score on this resample, then repeat the process thousands of times.

Cutting off the lowest 2.5% and the highest 2.5% of those scores leaves a 95% [confidence interval](/tutorials/machine-learning-basics/probability-and-statistics/#sampling-error). The 95% describes the procedure. If we could repeat the whole study with fresh test sets, about 95 in 100 of the intervals we built would contain the model's true score. With a small test set, the true share can be somewhat lower than 95%.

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

![Bootstrap accuracy of two spam filters](/images/machine-learning-basics/18m-bootstrap-comparison.png)

The right panel shows the difference on each resample. An unusually hard resample tends to pull both models down together, and the subtraction cancels that shared luck. B is ahead by 2.8 points, and the interval for the difference stays above zero, from 1.0 to 4.6 points. That's decent evidence that B is better on email like this. Whether one point would be worth switching for is a separate question.

The same loop works for recall, F1 or AUC, which is why the bootstrap is so handy. It does have limits. It can't know about kinds of email missing from the test set. If several rows come from the same person, draw whole people, for the reason we kept them together in [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation). The interval also says nothing about how much the model would change if you trained it again on other data. And with only five positives in the test set, a recall estimate is shaky however many times you resample them.

## Error analysis

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-in-practice/#error-analysis" data-from="The counts put a ceiling on each repair." data-to="tell you where to start.">How do you decide what to improve next in a model?</p>
</aside>

A metric tells you how often the model is wrong and nothing about why. Without knowing why, people tend to try whatever they've heard about most recently, usually a bigger model. Reading the mistakes takes an afternoon and often points somewhere else.

**Error analysis** means going through a sample of wrong predictions by hand and sorting them into kinds. Let the kinds come from what you see, and expect to regroup them once or twice. Suppose filter B from [bootstrap confidence intervals](#bootstrap-confidence-intervals) also got 46 of 500 validation emails wrong, and we read all 46.

| What went wrong | Emails |
| --- | --- |
| Newsletters the person had signed up for | 21 |
| Messages not written in English | 11 |
| Very short messages with a link | 8 |
| The label was wrong and the filter was right | 6 |

The counts put a ceiling on each repair. Fixing every newsletter mistake would bring 454 correct answers to 475, which takes accuracy from 90.8% to 95%. Solving the short messages completely would add less than two points. Nobody fixes a whole category in practice, but the ceilings tell you where to start.

They also suggest what to do. Newsletters might need a new feature, such as whether the person has opened mail from this sender before. The foreign-language messages probably need more training examples.

Six of the mistakes weren't the filter's fault. Wrong labels are common, and once the model is good they can make up a large part of its remaining errors. Before you correct them, remember that you've only looked at the cases where the model and the label disagree. Some of the emails counted as correct have wrong labels too, and there the filter made the same mistake as the person. Fixing only the first kind makes the score look better than it should.

Do all of this on [validation data](/tutorials/machine-learning-basics/generalization/#validation-sets), as we did here. If you read the test mistakes and then repair them one by one, the test set has become training material.

## Performance by group

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-in-practice/#performance-by-group" data-from="Both groups improved" data-to="now half the traffic.">Can accuracy go up in every group and still go down overall?</p>
</aside>

An average is dominated by the biggest group, and a model can do well on average while failing some people almost every time. A speech recognizer that struggles with one accent, for example, may lose only a point overall. For a person with that accent, it just doesn't work.

So compute the metric separately for each group that matters. A **slice** is a part of the data whose cases have something in common, such as the same language, device, region or age group. Error analysis is a good source of ideas, since any pattern you notice in the mistakes can become a slice.

Slices also explain changes in the overall number that make no sense otherwise. Here are two weeks of a made-up app.

| | Desktop | Mobile | Overall |
| --- | --- | --- | --- |
| Week 1 | 95% of 900 | 70% of 100 | 92.5% |
| Week 2 | 96% of 500 | 74% of 500 | 85.0% |

Both groups improved, and the overall accuracy fell by more than seven points. Mobile was always harder, and it is now half the traffic. Anyone watching only the last column would have gone looking for a bug.

Small slices need care. If the model gets 18 out of 20 right, that's 90%, but a 95% interval made for small counts, called the Wilson interval, runs from about 70% to 97%. The bootstrap is too optimistic with so few rows. And if you check forty slices, expect one or two to look unusual by luck alone. Treat a bad slice as a reason to collect more examples of it, then see whether the problem is still there.

When the slices are groups of people, a gap can mean that the model treats some of them unfairly. Which gap matters depends on the decision. For a loan, you might compare how often people who would have repaid are turned down in each group. Equalizing one measure often pulls another apart. For example, if two groups repay at different rates, turning down the same share of good borrowers in each can still leave more unpaid loans in one group. Somebody has to choose which measure matters more, and a formula can't make that choice for them.

## Offline and online results

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-in-practice/#offline-and-online-results" data-from="One reason is that the metric is only a stand-in." data-to="gets no credit.">Why can a model that wins offline fail to help users?</p>
</aside>

Everything so far has been **offline** evaluation, which scores a model on data that was already collected. It's cheap and safe, and it can't tell you how people will respond.

One reason is that the metric is only a stand-in. For example, a shop may want sales but score its model on predicted clicks, and people click on plenty of things they never buy. Another reason is that the data was shaped by whatever was running before. The old system chose what people saw, so a product it never showed never had a chance to be clicked. A new model that would have recommended it gets no credit.

Before launch, you can try the new model on real traffic without affecting anyone. In **shadow mode**, it gets the same requests as the old model, but its answers are only recorded and users never see them. That catches crashes, slow answers and strange inputs. To learn whether people are better off, you need an **A/B test**. Each user is assigned at random to the old version or the new one, and after a while you compare what happened. Because chance did the assigning, the two groups differ only in the version they got, apart from luck.

That luck is often bigger than people expect. Say 10,000 users see each version, and 5.0% of them buy something with the old one and 5.6% with the new. It sounds like a clear win. The 95% interval for the difference runs from about 0.0 to 1.2 points, though, and it just barely includes zero. For two shares $p_A$ and $p_B$ with $n$ users each, that interval is

$$
(p_B - p_A) \pm 1.96 \sqrt{\frac{p_A (1 - p_A)}{n} + \frac{p_B (1 - p_B)}{n}}
$$

The square root is the standard error of the difference, and it shrinks as $n$ grows. With 40,000 users each and the same percentages, the interval would run from 0.3 to 0.9 points. Small improvements on rare events take a lot of traffic to confirm, so work out how many users you'll need before you start.

A difference is usually called [statistically significant](/tutorials/machine-learning-basics/probability-and-statistics/#hypothesis-tests) when its 95% interval leaves out zero. If nothing has changed, that should happen by luck in about 5% of tests. The promise holds only if you look once, and the temptation is to check every morning and stop as soon as the result looks good. We simulated 20,000 tests in which both versions were identical, with 1,000 users a day on each side and 5% of them buying.

![False wins when nothing has changed](/images/machine-learning-basics/18m-peeking.png)

Checking daily and stopping at the first significant result declared a winner in 22% of two-week tests and 28% of four-week ones. Every extra look is another chance for a lucky result to count as significant. Decide the length beforehand and wait, or use one of the methods designed for repeated looks.

Watch a few other numbers during the test as well, such as complaints, refunds and loading time. For example, a larger pop-up may get more clicks and also drive people away.

## Distribution shift

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/evaluation-in-practice/#distribution-shift" data-from="The simplest is a change in the inputs." data-to="only the labels give it away.">What is the difference between a shift in the inputs and concept drift?</p>
</aside>

A model assumes that new cases resemble its training data, but the world keeps changing. Prices rise, new phones come out, and spammers learn how to get past your filter. The general name for this is **distribution shift**, and it comes in a few forms.

The simplest is a change in the inputs. When a delivery model trained in summer meets its first snow, for instance, it has to guess about conditions it hasn't seen. The balance of the classes can also change. If a disease goes from 10% of patients to 1%, precision drops and the probabilities come out too high. The section on [precision-recall curves](/tutorials/machine-learning-basics/evaluation-metrics/#precision-recall-curves) works through the numbers.

The hardest form is **concept drift**, where the relationship between inputs and labels changes. For example, in 2019 a spam filter could reasonably be suspicious of a message about face masks. In 2020 many such messages were ordinary notices from schools and employers. The inputs can look perfectly normal while the right answer for them has changed, and only the labels give it away.

In symbols, the first is a change in $P(x)$, the second a change in $P(y)$, and the third a change in $P(y \mid x)$. Each of the three shows up in a different way.

| What changes | Example | What you might notice first |
| --- | --- | --- |
| The inputs | The first snow for a delivery model trained in summer | Feature values that were rare or absent in training |
| The balance of the classes | A disease becomes ten times rarer | The average prediction moves |
| The link between inputs and labels | Messages about face masks before and after 2020 | Often nothing, until new labels arrive |

We simulated concept drift, the last row of the table. The rule linking two features to the label turns by 7 degrees each month, almost a quarter turn in a year, while the features themselves keep the same distribution.

![Accuracy as the rule behind the labels changes](/images/machine-learning-basics/18m-drift.png)

The model trained once starts at 83% and is close to guessing after a year. One that is retrained every month stays at 83%, but it gets 3,000 fresh, correct labels from the month before, which is a luxury. Real drift is rarely this steady. It can sit still for a year and then jump in a week.

Noticing a shift is hard, because labels often arrive late, as with loans, where it takes years to find out whether one gets repaid. In the meantime you can watch what is available right away, such as the distribution of each feature, the share of missing values and the average prediction. If the share of payments flagged as fraud triples overnight, something happened, even if you can't say yet whether it's fraud or a broken data feed.

Retraining on fresh data is the usual cure. You have to be careful, though, because the model helps to create that data. For example, a bank only learns whether a loan is repaid if it approved it, so the applicants its model rejected never show up with a label. Some companies let a small random share of cases through so that they have a sample the model didn't choose. And a retrained model is a new model, so it should have to beat the current one on recent data before it takes over.

## Key takeaways

- A score from a limited test set moves around by luck. Resample the test set to see how much, and use the same resamples for both models when you compare them.
- Reading mistakes and counting their kinds shows what a repair could be worth before anyone builds it.
- Compute the metric for groups as well as overall. A change in the mix of cases can move the average even when no group got worse.
- Offline scores can't show how people react. An A/B test can, if it has enough users and you don't stop it at the first good day.
- Inputs, class balance and the meaning of the labels can all change after launch. Watch inputs and predictions while you wait for labels.
- A model influences the data it is later trained on, so keep some cases that it didn't choose.

Some mistakes come from the table the model was given. The next chapter is about the blanks, odd values and awkward categories in that table.
