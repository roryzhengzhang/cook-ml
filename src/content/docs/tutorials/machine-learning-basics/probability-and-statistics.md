---
title: "Probability and Statistics"
description: "The ideas about chance that machine learning relies on: distributions, averages, standard deviation, the normal distribution, conditional probability, independence, sampling error and hypothesis tests."
sidebar:
  order: 1
  label: "Probability and Statistics"
lastUpdated: 2026-12-31
---

Machine learning models make predictions from incomplete information. For example, the size and age of an apartment don't fully determine its rent, and a patient's symptoms can fit more than one illness. Since a model usually can't be certain of the answer, we want it to tell us how likely each possible answer is. **Probability** gives us a way to express that as a number and to calculate with it.

**Statistics** deals with a related problem. We usually see only some of the cases, perhaps a few hundred customers out of millions, and we'd like to say something about all of them. To do that, we have to work out how much of what we see is a real pattern and how much depends on which customers happened to end up in our table.

You don't need much of either subject to begin with machine learning. This chapter covers the handful of ideas that keep coming back, and it leaves the more specialized ones to the chapters that use them.

## Distributions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#distributions" data-from="We describe the distribution with a curve, called" data-to="because only the total area has to be 1.">What is the difference between a probability and a probability density?</p>
</aside>

We can't say in advance how something uncertain will turn out, but we can often list the possible outcomes and say how likely each one is. A quantity whose value depends on chance is called a **random variable**. Examples include the number you roll with a die and tomorrow's temperature. We write the random variable as a capital $X$ and a particular value it can take as a small $x$.

The **distribution** of $X$ says how probability is spread over its possible values. How we write it down depends on whether those values can be listed one by one.

### Discrete variables

A **discrete** random variable has separate values that you can list, such as the faces of a die or a number of days. We can give each value its own probability, written

$$
p(x) = P(X = x)
$$

This function is called the **probability mass function**. Probabilities can't be negative, and over all possible values they add up to 1:

$$
p(x) \ge 0, \qquad \sum_x p(x) = 1
$$

The symbol $\sum$ means add up over all the values of $x$. For a fair die, $p(x) = 1/6$ for each number from 1 to 6.

A probability of 0.3 doesn't tell you much about a single case. Over many similar cases, it means the thing happens about 30% of the time.

The left panel of [the figure below](#two-distributions) shows a distribution with more values. It gives the number of rainy days in ten, if every day has a 30% chance of rain and one day's weather doesn't affect the next. Each bar is the probability of one count. The tallest bar is at three rainy days, and even that has a probability of only $p(3) \approx 0.27$.

<div id="two-distributions"></div>

![A count and a measurement](/images/machine-learning-basics/18n-two-distributions.png)

### Continuous variables

In the previous case, the number of rainy days comes from counting. It can be three or four but nothing in between, so each value gets its own bar in the left panel of [the figure](#two-distributions), and the height of the bar is its probability.

Other quantities come from measuring, such as height, temperature, weight and time. A measurement can take any value within a range, so there are no gaps between the possible values. A variable like this is called **continuous**. It has infinitely many possible values, which means we can't list them and give each one its own probability. The total probability of 1 is spread over the whole range, and the probability of any single exact value is zero.

The right panel of [the figure](#two-distributions) shows a second example, the heights of adults, with made-up numbers. Here we ask about a range of values, such as the chance that someone is between 170 and 180 cm tall. We describe the distribution with a curve, called the **probability density function** and written $f(x)$. The probability of landing in a range is the area under the curve over that range:

$$
P(a \le X \le b) = \int_a^b f(x) \, dx
$$

The integral sign $\int$ stands for that area. In the right panel, the shaded area says that about 42% of adults are between 170 and 180 cm tall. A density follows the same two rules as before, with the total area in place of the sum:

$$
f(x) \ge 0, \qquad \int_{-\infty}^{\infty} f(x) \, dx = 1
$$

The height of the curve isn't a probability. It tells you how much probability there is per unit of $x$, here per centimeter. To get a probability, multiply it by the width of a narrow range around $x$, which we'll call $\Delta$:

$$
P\left(x - \tfrac{\Delta}{2} \le X \le x + \tfrac{\Delta}{2}\right) \approx f(x) \, \Delta
$$

At 170 cm the curve is about 0.057 high. A range 1 cm wide around 170 therefore holds about 5.7% of people.

A density can be larger than 1, because only the total area has to be 1. For example, if a value is equally likely to fall anywhere between 0 and 0.5, the density is a flat line at height 2, since $2 \times 0.5 = 1$. The figure below shows it next to a range four times as wide, where the line drops to 0.5.

![Two densities with the same area](/images/machine-learning-basics/18n-density-above-one.png)

This table compares the two kinds of variable.

| | Discrete | Continuous |
| --- | --- | --- |
| Where the values come from | Counting or listing | Measuring |
| Possible values | Separate, with gaps between them | Any point in a range |
| Described by | Probability mass function $p(x)$ | Probability density function $f(x)$ |
| Probability of one exact value | $p(x)$ | 0 |
| Probability of a range | Sum of $p(x)$ over the range | Area under $f(x)$ over the range |
| Example | Rainy days in ten | Height |

### Cumulative distribution

Both kinds of variable can also be described by the probability of getting a value of $x$ or less. This is the **cumulative distribution function**:

$$
F(x) = P(X \le x)
$$

For a discrete variable, you get $F(x)$ by adding up $p$ for every value up to $x$. For a continuous one, you take the area under the density up to $x$. That also gives the relationship between the density and the cumulative distribution, since the density is the slope of $F$:

$$
F(x) = \int_{-\infty}^{x} f(t) \, dt, \qquad f(x) = \frac{dF(x)}{dx}
$$

Where the density is high, $F$ rises quickly, because many values fall there. The probability of a range is the difference between two values of $F$. For the heights, $F(180) \approx 0.923$ and $F(170) = 0.5$, and subtracting gives the same 42% as the shaded area.

## Expected value

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#expected-value" data-from="A few extreme values can pull a mean" data-to="says more about a typical person.">When is the median a better summary than the mean?</p>
</aside>

A distribution describes all the values a random variable can take and how likely they are. To compare two distributions or make a decision, it helps to summarize each one with a single number. The **expected value**, or expectation, is the average result we'd get if we could repeat the same random process many times. Values that are more likely come up more often, so they count for more in that average. To compute it, multiply each value by its probability and add up the results.

$$
\mathbb{E}[X] = \sum_x x \, P(X = x)
$$

For a continuous variable, the density takes the place of the probabilities and the sum becomes an integral, $\mathbb{E}[X] = \int x \, f(x) \, dx$.

Suppose a phone has a 4% chance of needing a \$300 repair this year, and otherwise costs nothing. The expected cost is $0.04 \times 300 + 0.96 \times 0$, or \$12. Nobody will ever pay \$12. An insurer with 10,000 such customers, though, can count on paying out something close to \$120,000.

In practice, we rarely know the true probabilities. What we have is a sample of observed values $x_1, \dots, x_n$, so we estimate the expected value with their average, called the **sample mean**:

$$
\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i
$$

The sample mean changes from one sample to the next, and it tends to get closer to the expected value as the sample grows. The section on [sampling error](#sampling-error) shows how far off it's likely to be.

A few extreme values can pull a mean far away from the typical case, because every value is added to the total. The **median** is the value in the middle when the data is sorted, or the average of the middle two when the count is even. It depends on the order of the values, so making the largest one even larger doesn't change it. Suppose nine people in a room earn \$50,000 and the tenth earns \$5 million. The mean is \$545,000, which is far from what anyone there earns, while the median is \$50,000. Use the mean when the total matters, as in the insurer's costs. The median says more about a typical person.

## Variance and standard deviation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#variance-and-standard-deviation" data-from="Usually we only have a sample" data-to="gives the right variance on average.">Why do we divide by n − 1 when estimating a variance from a sample?</p>
</aside>

An average doesn't tell you how much the values vary. Say we time five waits for each of two bus lines, in minutes.

| | Waits | Mean | Standard deviation |
| --- | --- | --- | --- |
| Line A | 8, 9, 10, 11, 12 | 10 | 1.4 |
| Line B | 1, 2, 10, 18, 19 | 10 | 7.6 |

Both lines have a mean wait of 10 minutes. You can plan around line A, while line B might leave you waiting for 19 minutes.

To measure the spread, subtract the mean $\mu$ from each value. Those differences add up to zero, since the ones above and below cancel, so we square them first. The average squared difference is the **variance**.

$$
\text{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right]
$$

For line A the differences are −2, −1, 0, 1 and 2. Their squares average to 2. That number is in squared minutes, which nobody has a feeling for, so we take the square root and get back to minutes. This is the **standard deviation**, written $\sigma$:

$$
\sigma = \sqrt{\text{Var}(X)} = \sqrt{\mathbb{E}\left[(X - \mu)^2\right]}
$$

Line A comes to $\sqrt{2}$, about 1.4 minutes, and you can read it as a typical distance from the mean.

So far we've divided by $n$, which is right when the data includes everyone we care about. Usually we only have a sample and want to estimate the spread of the larger group. The sample mean $\bar{x}$ is calculated from the same values, so they sit a little closer to it than to the true mean, and the spread comes out slightly too small.

To correct for that, look at how many of the differences are free to vary. Differences from the sample mean always add up to zero, so once you know all but one of them, the last one is already decided. With five values, only four differences tell us something new about the spread. So we divide by $n - 1$ instead of $n$, which gives the right variance on average. Its square root is the **sample standard deviation**, which many tools report by default:

$$
s = \sqrt{\frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2}
$$

For line A that gives 1.6. With hundreds of rows you won't notice the difference.

A value on its own doesn't tell you whether it's typical or unusual. That depends on the mean and on how much the values vary. The **z-score** combines the two by counting how many standard deviations a value is above or below the mean.

$$
z = \frac{x - \mu}{\sigma}
$$

If heights have a mean of 170 cm and a standard deviation of 7, someone who is 184 cm tall has a z-score of 2. A z-score has no units, so it also lets us compare values measured on different scales, such as a person's height and weight.

## The normal distribution

When many small, independent effects add up, their total tends to follow a **normal distribution**, also called the Gaussian. Height is a good example. It depends on a large number of genes, along with nutrition and health, and each one makes a person slightly taller or shorter. For most people these effects partly cancel out, so their height ends up near the mean. To be extremely tall, far more of them than usual have to push upward, which is rare. That gives the distribution its bell shape, with most values in the middle and fewer on both sides.

The individual effects don't have to be normal themselves. What matters is that there are many of them, that they're independent, and that no single one dominates. This is why the same shape turns up in so many places, from measurement errors to the [averages of samples](#sampling-error).

A normal distribution is completely described by two numbers, the mean $\mu$ for the center and the standard deviation $\sigma$ for the width. We write $X \sim \mathcal{N}(\mu, \sigma^2)$, and the [density](#distributions) is

$$
f(x) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\left( -\frac{(x - \mu)^2}{2\sigma^2} \right)
$$

The fraction in front makes the total area 1. The exponent contains the squared z-score, so the curve drops quickly as you move away from the mean.

The mean and standard deviation are enough to tell how common any range of values is. About 68% of a normal distribution lies within one standard deviation of the mean, 95% within two, and 99.7% within three. People often call these the one, two and three sigma ranges, after the symbol $\sigma$. The 95% figure is why a z-score of 2 is fairly unusual. Only about 2.3% of people would be taller than our 184 cm person.

Not everything is normal, though. Incomes and city sizes have a long tail on one side, and price swings on a stock market contain far more extreme days than a bell curve allows. If you assume a normal distribution there, you'll badly underestimate how often extreme values occur.

## Conditional probability

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#conditional-probability" data-from="The 40% is measured among rainy days" data-to="among late trains.">Why isn&#x27;t P(A | B) the same as P(B | A)?</p>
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

The order of the two events matters, because the one after the bar decides which cases we keep. If you hear that the train was late and want to guess the weather, you need $P(\text{rain} \mid \text{late})$. That's 20 out of 35, or 57%. The 40% is measured among rainy days and the 57% among late trains. Mixing up the two is one of the most common mistakes people make with probabilities. To calculate one from the other, you also need to know how common rain and late trains are. [Bayes' rule](/tutorials/machine-learning-basics/naive-bayes/#bayes-rule) shows how to combine them.

Conditional probability matters in machine learning because many classifiers are built to estimate one. They look for $P(y \mid x)$, the probability of a label $y$ given the features $x$. In a spam filter, $x$ is the words in an email and $y$ says whether it's spam. [Logistic regression](/tutorials/machine-learning-basics/logistic-regression/) learns this probability directly, and [naive Bayes](/tutorials/machine-learning-basics/naive-bayes/) works it out with Bayes' rule.

## Independence

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#independence" data-from="A correlation of 0 doesn&#x27;t prove independence" data-to="could still be linked by a curve.">Does zero correlation mean that two variables are independent?</p>
</aside>

Two events are **independent** when learning about one leaves the probability of the other as it was. For example, knowing that one coin came up heads doesn't change what you'd expect from a second coin.

Independence makes calculations easy. The formula for conditional probability can be rearranged to $P(A \text{ and } B) = P(A \mid B) \, P(B)$. When the events are independent, $P(A \mid B)$ is just $P(A)$, so the two probabilities can be multiplied.

$$
P(A \text{ and } B) = P(A) \, P(B)
$$

So the probability of ten heads in a row with a fair coin is $0.5^{10}$, about 1 in 1,000. Many models are fitted by looking for the settings that make the whole table most probable. We usually treat the rows as independent, so that probability is the product of the probabilities of the rows.

It's also an easy assumption to get wrong. If a disk has a 1% chance of failing in a given year, two independent disks would both fail in only 1 year out of 10,000. But if they sit in the same computer, one power surge can take out both, and that will happen far more often than 1 in 10,000. Rows in a table can be tied together in the same way, so ten photos of one patient tell you less than one photo each of ten patients.

Independence only says whether two things are related at all. Often we also want to know how strongly. Two quantities that tend to rise and fall together are said to be **correlated**. Height and weight are an example, since taller people tend to be heavier. The **correlation** is a number between −1 and 1 that measures how closely they follow a straight line.

$$
\rho = \frac{\mathbb{E}\left[(X - \mu_X)(Y - \mu_Y)\right]}{\sigma_X \, \sigma_Y}
$$

The top is called the **covariance**. The product inside it is positive when $X$ and $Y$ are on the same side of their means, and negative when they're on opposite sides. Dividing by the two standard deviations removes the units and keeps the result between −1 and 1. The correlation is negative when one tends to fall as the other rises, and 0 when there's no straight-line trend either way. A correlation of 0 doesn't prove independence, because the quantities could still be linked by a curve. And a strong correlation doesn't say that one causes the other. The section on [correlation and causation](/tutorials/machine-learning-basics/linear-regression/#correlation-and-causation) explains why.

## Sampling error

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#sampling-error" data-from="Averages of many independent values are close to normal" data-to="aren&#x27;t too wild.">What does the central limit theorem say?</p>
</aside>

We often want to know something about a large group, such as all the voters in a country, but we can only collect data from a small part of it. The result from that sample will usually be a little off, and another sample would give a slightly different one. **Sampling error** is the gap between a sample's result and the true value for the whole group. We need to know how large it's likely to be before we can trust a poll, or say that one model is really better than another.

Collecting more data makes the result more accurate. The **law of large numbers** says that the average of a sample gets close to the true expected value as the sample grows. It doesn't say how large the sample has to be, and a small one can still be far off.

To say how far off an average is likely to be, we need to know how much it varies from one sample to the next. Imagine drawing many samples of $n$ independent cases and writing down the average of each one. The standard deviation of those averages is called the **standard error**.

$$
\text{standard error} = \frac{\sigma}{\sqrt{n}}
$$

The square root appears because variances of independent values add up. The sum of $n$ values has variance $n\sigma^2$, so its standard deviation is $\sqrt{n}\,\sigma$, and dividing by $n$ to get the average leaves $\sigma / \sqrt{n}$. To cut the error in half, you need four times as much data.

Say 60% of a city supports a new park, and a poll asks people at random. A yes-or-no answer counted as 1 or 0 has a standard deviation of $\sqrt{p(1-p)}$, where $p$ is the share of yes answers. With $p = 0.6$ that's 0.49. With 25 people the standard error is 0.098, or 9.8 percentage points, and with 400 it's 2.45.

![How averages settle down](/images/machine-learning-basics/18n-sampling-error.png)

The left panel shows the results of many polls of each size. About 95% of the small polls land within two standard errors of 60%, which is between 40% and 80%, so some of them get the majority wrong. The large ones land between 55% and 65%.

The right panel shows waiting times. Single waits are badly skewed, with many short ones and a few very long ones. Averages of 40 waits form something close to a bell curve anyway. That's the **central limit theorem**. Averages of many independent values are close to normal, whatever shape the values had, as long as extreme values aren't too wild. The average of $n$ such values is approximately normal with mean $\mu$ and standard deviation $\sigma / \sqrt{n}$.

The bell shape tells us how far off an average is likely to be, because about 95% of a normal distribution lies within two standard deviations of its mean. In a reasonably large sample, the average will therefore be within two standard errors of the truth about 95% of the time. A **confidence interval** uses this to give a range of plausible values for the truth. Going two standard errors to each side of your average gives an approximate 95% confidence interval.

$$
\bar{x} \pm 2 \, \frac{\sigma}{\sqrt{n}}
$$

If 60% of the 400 people in a poll say yes, the interval runs from about 55% to 65%. We rarely know the true $\sigma$, so we use the standard deviation of the sample in its place. The 95% describes the method, so if we made 100 intervals this way, about 95 of them would contain the true value.

None of this helps if the sample is lopsided, meaning that some kinds of people are much more likely to be in it than others. A poll that only reaches people with landlines can ask a million of them and still be wrong, because the standard error only measures random variation and can't show who was left out.

## Hypothesis tests

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/probability-and-statistics/#hypothesis-tests" data-from="Then it asks how often a result" data-to="can&#x27;t tell you how likely that is.">What does a p-value tell you, and what doesn&#x27;t it tell you?</p>
</aside>

Sometimes the question is whether there is anything to explain at all. When a new version of a website sells a bit more, or a model scores a bit higher, the difference might be nothing but chance.

A **hypothesis test** checks whether chance alone could explain a result. It starts from the **null hypothesis**, the assumption that there is no real effect. Then it asks how often a result at least as extreme as ours would turn up if that assumption were true. This probability is the **p-value**. A small one means the result would be rare by chance alone, which counts as evidence against the null hypothesis.

$$
p = P(\text{a result at least as extreme as ours} \mid \text{null hypothesis})
$$

Suppose a coin lands heads 60 times in 100 flips. A fair coin gives 60 or more heads, or 40 or fewer, in about 5.7% of such experiments. We count both sides because 40 heads would have looked just as suspicious. So the p-value is 0.057. By custom, results below 5% are called **statistically significant**, so this one just misses.

The 5.7% is easy to misread. It was computed by assuming that the coin is fair, so it can't tell you how likely that is. To answer that question you'd need to know how common bent coins are in the first place. Missing the cutoff isn't proof of a fair coin either. With only 100 flips, a coin that lands heads 55% of the time would miss the cutoff in about 86% of experiments.

Significant doesn't mean important. With millions of users, a difference of a tenth of a percentage point can be significant and still be too small to matter. Significance also loses its meaning if you run many tests and report the best one, since 5% of the tests where nothing is going on will pass by luck. An estimate with a confidence interval is often more useful, because it shows how big the effect might be. Tests and intervals usually agree. When a 95% interval for a difference leaves out zero, the p-value is normally below 5%.

### Common tests

All hypothesis tests follow the same logic, but the calculation depends on the data. To choose one, ask whether you're comparing averages or shares, how many groups there are, and whether the groups contain the same cases.

| Test | What it compares | Null hypothesis | Example question |
| --- | --- | --- | --- |
| **One-sample t-test** | The average of one group with a fixed value | The true average equals that value | Is the average delivery time 30 minutes, as promised? |
| **Two-sample t-test** | The averages of two separate groups | Both groups have the same true average | Do customers in two cities spend different amounts? |
| **Paired t-test** | Two measurements of the same cases | The average difference is zero | Is the new model faster than the old one on the same inputs? |
| **ANOVA** | The averages of three or more groups | All the true averages are equal | Does average spending differ between four store layouts? |
| **Two-proportion z-test** | The shares of two separate groups | Both groups have the same true share | Does a new web page get more visitors to buy? |
| **Chi-squared test** | Two categorical variables | The variables are independent | Is the choice of plan related to the customer's country? |
| **Permutation test** | Any statistic, such as the median, in two groups | The group labels make no difference | Is the median wait different at two clinics? |

The t-tests and the z-test in the table work like a [z-score](#variance-and-standard-deviation). They measure how far the result is from what the null hypothesis predicts, in standard errors. For one average $\bar{x}$ and a fixed value $\mu_0$, that's

$$
t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}
$$

where $s$ is the sample standard deviation. The further $t$ is from zero, the smaller the p-value. A **z-test** uses the normal distribution to get the p-value. A **t-test** uses a slightly wider curve, because $s$ is itself an estimate and can be off in a small sample. With hundreds of cases the two give nearly the same answer.

A permutation test skips the formula. It shuffles the group labels many times and counts how often the shuffled data gives a difference at least as large as the real one.

Use a paired test whenever both measurements come from the same cases. It looks only at the difference within each case, so the variation from one case to another doesn't hide a small effect.

## Key takeaways

- A distribution says which values are possible and how likely each one is. For measurements, probability is the area under a density curve.
- The expected value is the long-run average. The standard deviation says how far values typically are from it.
- In a normal distribution, about 95% of values lie within two standard deviations of the mean. Long-tailed data doesn't follow that rule.
- The chance of A given B can be very different from the chance of B given A.
- Multiplying probabilities is only right when the events are independent, and things that share a cause usually aren't.
- The error of an average shrinks with the square root of the sample size. A bigger sample doesn't fix a lopsided one.
- A p-value says how surprising the data would be if nothing were going on. It isn't the probability that nothing is going on.

The next chapter starts with a table of past cases and uses it to predict a new one.
