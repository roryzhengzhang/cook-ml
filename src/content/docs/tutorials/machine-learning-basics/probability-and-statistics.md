---
title: "Probability and Statistics"
description: "The ideas about chance that machine learning relies on: distributions, averages, standard deviation, the normal distribution, conditional probability, independence, sampling error and hypothesis tests."
sidebar:
  order: 1
  label: "Probability and Statistics"
lastUpdated: 2026-12-31
---

Data never tells the whole story. Two apartments that look the same on paper rent for different amounts, and two patients with the same symptoms turn out to have different illnesses. A model that learns from such data has to live with uncertainty, and probability is the language for describing it.

Statistics works from the other side. We only ever see some of the cases, a few hundred customers out of millions, and we'd like to say something about the rest. That means working out how much of what we see is a real pattern and how much is the luck of who ended up in our table.

You don't need much of either subject to begin with machine learning. This chapter covers the handful of ideas that keep coming back, and it leaves the more specialized ones to the chapters that use them.

## Distributions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#distributions" data-from="The height of the curve at one point" data-to="isn&#x27;t a probability.">If a curve has a height of 0.06 at 170 cm, is 6% the chance of being 170 cm tall?</p>
</aside>

We can't say in advance how something uncertain will turn out, but we can often list the possible outcomes and say how likely each one is. A quantity whose value depends on chance is called a **random variable**. The number you roll with a die is one, and so is tomorrow's temperature. The list of its possible values with their probabilities is its **distribution**. For a fair die, that's the numbers 1 to 6 with a probability of 1/6 each.

Probabilities lie between 0 and 1, and over all possible outcomes they add up to 1. A probability of 0.3 doesn't tell you much about a single case. Over many similar cases, it means the thing happens about 30% of the time.

Counts can be listed one by one. If every day has a 30% chance of rain and one day's weather doesn't affect the next, the number of rainy days in ten follows the distribution on the left. Three rainy days is the most likely result, and even that has a probability of only 27%.

![A count and a measurement](/images/machine-learning-basics/18n-two-distributions.png)

Measurements don't work that way, because between any two heights there is always another one. The chance that someone is exactly 170 cm tall, to endless decimals, is zero. So for measurements we use a curve, called a **density**, and read probabilities from the area under it. In the right panel, with made-up numbers for adults, the shaded area says that about 42% are between 170 and 180 cm tall.

The height of the curve at one point shows how crowded the values are around there, and it isn't a probability. In a narrow distribution it can even go above 1. Only the total area has to be 1.

## Expected value

A distribution holds a lot of detail, and often we need one number to plan with. The most common choice is the average we'd get in the long run, called the **expected value** or expectation. To compute it, multiply each value by its probability and add up the results.

$$
\mathbb{E}[X] = \sum_x x \, P(X = x)
$$

Here $X$ is the random variable and $x$ is one value it can take. $P(X = x)$ is the probability of that value, and $\sum$ means add up over all of them.

Suppose a phone has a 4% chance of needing a \$300 repair this year, and otherwise costs nothing. The expected cost is $0.04 \times 300 + 0.96 \times 0$, or \$12. Nobody will ever pay \$12. An insurer with 10,000 such customers, though, can count on paying out something close to \$120,000.

When we have data and no list of probabilities, we use the average of the values we saw, which is the ordinary **mean**. It estimates the expected value, and the section on [sampling error](#sampling-error) looks at how good that estimate is.

A few extreme values can pull a mean far away from the typical case. The **median**, the middle value after sorting, stays put. When nine people in a room earn \$50,000 and the tenth earns \$5 million, the mean is \$545,000 and the median is still \$50,000. The mean is the right number for a total bill, and the median says more about a typical person.

## Variance and standard deviation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#variance-and-standard-deviation" data-from="Both lines have a mean wait" data-to="waiting for 19 minutes.">What does an average leave out?</p>
</aside>

Two things can have the same average and behave very differently. Say we time five waits for each of two bus lines, in minutes.

| | Waits | Mean | Standard deviation |
| --- | --- | --- | --- |
| Line A | 8, 9, 10, 11, 12 | 10 | 1.4 |
| Line B | 1, 2, 10, 18, 19 | 10 | 7.6 |

Both lines have a mean wait of 10 minutes. You can plan around line A, while line B might leave you waiting for 19 minutes.

To measure the spread, subtract the mean $\mu$ from each value. Those differences add up to zero, since the ones above and below cancel, so we square them first. The average squared difference is the **variance**.

$$
\text{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right]
$$

For line A the differences are −2, −1, 0, 1 and 2. Their squares average to 2. That number is in squared minutes, which nobody has a feeling for, so we take the square root and get back to minutes. This is the **standard deviation**, written $\sigma$. Line A comes to about 1.4 minutes, and you can read it as a typical distance from the mean.

Software may give you a slightly larger number. We divided by the number of values, $n$. When those values are only a sample of a larger group, they sit a bit closer to their own mean than to the true one, and dividing by $n - 1$ makes up for it. For line A that gives 1.6. With hundreds of rows you won't notice the difference.

Dividing by the standard deviation also lets us compare things measured in different units. A value's **z-score** is its distance from the mean counted in standard deviations. If heights have a mean of 170 cm and a standard deviation of 7, someone who is 184 cm tall has a z-score of 2.

## The normal distribution

Many measurements pile up around the middle and thin out evenly on both sides. The usual model for this is the bell curve, known as the **normal distribution** or Gaussian. Two numbers describe it completely. The mean says where the center is, and the standard deviation says how wide the bell is.

Once you know those two, you know how common any range of values is. About 68% of a normal distribution lies within one standard deviation of the mean, 95% within two, and 99.7% within three. That's why a z-score of 2 is fairly unusual. Only about 2.3% of people would be taller than our 184 cm person.

Sums of many small, unrelated influences tend to come out close to normal, which is part of why the shape is so common. It's still an assumption, and sometimes a poor one. Incomes and city sizes have a long tail on one side, and price swings on a stock market contain far more extreme days than a bell curve allows. A model that trusts the curve will treat those days as nearly impossible.

## Conditional probability

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#conditional-probability" data-from="The 40% is measured among rainy days" data-to="among late trains.">Why is the chance of a late train on a rainy day different from the chance of rain on a day with a late train?</p>
</aside>

Most predictions use something we already know. The chance that a train is late may be modest overall and much higher when it rains. A probability that takes some known fact into account is a **conditional probability**, written $P(\text{late} \mid \text{rain})$. The bar is read as "given".

Here are 200 made-up days on one railway line.

| | Late | On time | Total |
| --- | --- | --- | --- |
| **Rain** | 20 | 30 | 50 |
| **Dry** | 15 | 135 | 150 |
| **Total** | 35 | 165 | 200 |

Overall, the train was late on 35 of 200 days, or 17.5%. To condition on rain, keep only the 50 rainy days and throw the rest away. The train was late on 20 of them, so $P(\text{late} \mid \text{rain})$ is 40%. On dry days it's 10%.

In general, we take the cases where both things happened and divide by all the cases where the condition holds.

$$
P(A \mid B) = \frac{P(A \text{ and } B)}{P(B)}
$$

Order matters. If you hear that the train was late and want to guess the weather, you need $P(\text{rain} \mid \text{late})$. That's 20 out of 35, or 57%. The 40% is measured among rainy days and the 57% among late trains. Mixing up the two is one of the most common mistakes people make with probabilities, and [Bayes' rule](/tutorials/machine-learning-basics/naive-bayes/#bayes-rule) is the formula that gets you from one to the other.

Many of the models in later chapters try to learn a conditional probability. Given the words in an email, how likely is it to be spam?

## Independence

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#independence" data-from="one power surge can take out both" data-to="far more often than 1 in 10,000.">Two disks each fail 1% of the time. Is the chance of losing both 1 in 10,000?</p>
</aside>

Some facts tell you nothing about each other. Knowing that one coin came up heads doesn't change what you'd expect from a second coin. Two events are **independent** when learning about one leaves the probability of the other as it was.

Independence makes calculations easy, because the probabilities can simply be multiplied.

$$
P(A \text{ and } B) = P(A) \, P(B)
$$

Ten heads in a row with a fair coin has a probability of $0.5^{10}$, about 1 in 1,000. This product shows up whenever a model is fitted to a table, since we usually treat the rows as independent and multiply their probabilities.

It's also an easy assumption to get wrong. If a disk has a 1% chance of failing in a given year, two independent disks would both fail in only 1 year out of 10,000. But if they sit in the same computer, one power surge can take out both, and that will happen far more often than 1 in 10,000. Rows in a table can be tied together in the same way. Ten photos of one patient don't tell you as much as photos of ten patients.

Two quantities that tend to rise and fall together are said to be **correlated**. Height and weight are an example, since taller people tend to be heavier. The **correlation** is a number between −1 and 1 that measures how closely they follow a straight line. It's negative when one tends to fall as the other rises, and 0 when there's no straight-line trend either way. A correlation of 0 doesn't prove independence, because the quantities could still be linked by a curve. And a strong correlation doesn't say that one causes the other, as we'll see with [ice cream sales](/tutorials/machine-learning-basics/linear-regression/#coefficient-interpretation).

## Sampling error

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#sampling-error" data-from="To cut the error in half" data-to="four times as much data.">If 100 test cases aren't precise enough, how many do you need to halve the error?</p>
</aside>

Nearly every number we compute from data is an estimate, since a different set of rows would have given a different one. We can't remove that uncertainty, but we can say how large it is.

Collecting more data helps, and the **law of large numbers** promises it. As the sample grows, its average gets close to the true expected value and stays there. The law says nothing about how soon that happens, or about small samples, which can be far off.

For that we need the spread of the average itself. Imagine drawing many samples of $n$ independent cases and writing down the average of each one. The standard deviation of those averages is called the **standard error**.

$$
\text{standard error} = \frac{\sigma}{\sqrt{n}}
$$

Because of the square root, progress gets slower and slower. To cut the error in half, you need four times as much data.

Say 60% of a city supports a new park, and a poll asks people at random. A yes-or-no answer counted as 1 or 0 has a standard deviation of $\sqrt{p(1-p)}$, where $p$ is the share of yes answers. With $p = 0.6$ that's 0.49. With 25 people the standard error is 0.098, or 9.8 percentage points, and with 400 it's 2.45.

![How averages settle down](/images/machine-learning-basics/18n-sampling-error.png)

About 95% of the small polls land within two standard errors of 60%, which is between 40% and 80%, so some of them get the majority wrong. The large ones land between 55% and 65%.

The right panel shows something else. Single waiting times there are badly skewed, with many short ones and a few very long ones. Averages of 40 waits form something close to a bell curve anyway. That's the **central limit theorem**. Averages of many independent values are close to normal, whatever shape the values had, as long as extreme values aren't too wild.

Together these give a handy rule. In a reasonably large sample, the average will be within two standard errors of the truth about 95% of the time. Turned around, a range of two standard errors on each side of your average is an approximate 95% **confidence interval**. We rarely know the true $\sigma$, so we use the standard deviation of the sample in its place. The 95% describes the method, so if we made 100 intervals this way, about 95 of them would contain the true value.

None of this helps if the sample is lopsided. A poll that only reaches people with landlines can ask a million of them and still be wrong, because the formula only covers the luck of the draw.

## Hypothesis tests

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#hypothesis-tests" data-from="It was computed by assuming" data-to="can&#x27;t tell you how likely that is.">Does a p-value of 0.057 mean there's a 5.7% chance that the coin is fair?</p>
</aside>

Sometimes the question is whether there is anything to explain at all. A new version of a website sells a bit more, or a model scores a bit higher, and the difference might be nothing but chance.

A **hypothesis test** starts by assuming that chance is the whole story, which is called the **null hypothesis**. Then it asks how often a result at least as extreme as ours would turn up in that world. The answer is the **p-value**.

Suppose a coin lands heads 60 times in 100 flips. A fair coin gives 60 or more heads, or 40 or fewer, in about 5.7% of such experiments. We count both sides because 40 heads would have looked just as suspicious. So the p-value is 0.057. By custom, results below 5% are called **statistically significant**, so this one just misses.

The 5.7% is easy to misread. It was computed by assuming that the coin is fair, so it can't tell you how likely that is. To answer that question you'd need to know how common bent coins are in the first place. Missing the cutoff isn't proof of a fair coin either. With only 100 flips, a coin that lands heads 55% of the time would miss the cutoff in about 86% of experiments.

Significant doesn't mean important. With millions of users, a difference of a tenth of a percentage point can be significant and still be too small to matter. Significance also loses its meaning if you run many tests and report the best one, since 5% of the tests where nothing is going on will pass by luck. An estimate with a confidence interval is often more useful, because it shows how big the effect might be. Tests and intervals usually agree. When a 95% interval for a difference leaves out zero, the p-value is normally below 5%.

## Key takeaways

- A distribution says which values are possible and how likely each one is. For measurements, probability is the area under a density curve.
- The expected value is the long-run average. The standard deviation says how far values typically are from it.
- In a normal distribution, about 95% of values lie within two standard deviations of the mean. Long-tailed data doesn't follow that rule.
- The chance of A given B can be very different from the chance of B given A.
- Multiplying probabilities is only right when the events are independent, and things that share a cause usually aren't.
- The error of an average shrinks with the square root of the sample size. A bigger sample doesn't fix a lopsided one.
- A p-value says how surprising the data would be if nothing were going on. It isn't the probability that nothing is going on.

With these ideas in hand, we can turn to learning itself. The next chapter starts with a table of past cases and uses it to predict a new one.
