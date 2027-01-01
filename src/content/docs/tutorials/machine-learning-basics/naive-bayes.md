---
title: "Naive Bayes"
description: "How to classify by describing each class: Bayes' rule, Gaussian discriminant analysis, the independence assumption, word counts, smoothing, and overconfident probabilities."
sidebar:
  order: 6
  label: "Naive Bayes"
lastUpdated: 2026-12-31
---

Logistic regression learns where two classes separate, and that's all it learns. It never describes what either class looks like. You could ask it whether a message is spam, but it has no idea what a typical spam message contains.

We could start from the other end. Describe each class separately, then ask which description fits a new case better. Training becomes very easy, because describing a class mostly means counting and averaging. Adding a new class later is easy too, since the descriptions of the old ones don't change.

Two things stand in the way. We need a rule for turning "this looks like something a spammer would write" into a probability of spam, and it's surprisingly easy to get that step wrong. We also need descriptions simple enough to learn from the data we have. **Naive Bayes** handles the second problem with an assumption that is almost never true, and it often works anyway.

## Bayes' rule

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/naive-bayes/#bayes-rule" data-from="Sick people are so rare here" data-to="swamp the correct alarms.">How can a test that catches 90% of sick people be wrong about most of the people it flags?</p>
</aside>

Data usually tells us how often each class produces some piece of evidence. What we want to know runs the other way. Given the evidence, how likely is each class? The two are easy to mix up, and they can be very far apart.

Medical tests are the classic case. Take a disease that 1% of people have, and a test that comes back positive for 90% of the sick and for 5% of the healthy. These numbers are made up. Your test is positive. Many people would guess that they have about a 90% chance of being sick.

Count it out for 10,000 people. About 100 are sick, and 90 of them test positive. Of the 9,900 healthy people, 5% test positive as well, and that's 495. So 585 people get a positive result and only 90 of them are sick, which is about 15%. In the language of [precision and recall](/tutorials/machine-learning-basics/classification-metrics/#precision-and-recall), the test has a recall of 90% and a precision of 15%.

![Positive tests in a group of 10,000](/images/machine-learning-basics/18f-positive-tests.png)

Sick people are so rare here that even a small error rate among the healthy is enough to swamp the correct alarms. Your result still matters, since it took you from 1% to 15%. It just can't get you to 90% by itself.

**Bayes' rule** is this calculation written as a formula. We write $P(\text{sick} \mid +)$ for the probability of being sick given a positive test. The bar is read as "given".

$$
P(\text{sick} \mid +) = \frac{P(+ \mid \text{sick})\, P(\text{sick})}{P(+)} = \frac{0.9 \times 0.01}{0.9 \times 0.01 + 0.05 \times 0.99} \approx 0.154
$$

The bottom is the overall chance of a positive test. It adds up both ways of getting one, being sick and being healthy.

What we believed before the test, 1%, is called the **prior**. The 15% we end up with is the **posterior**. In between sits $P(+ \mid \text{sick})$, which says how well the class explains the evidence. It's the same idea as the [likelihood](/tutorials/machine-learning-basics/logistic-regression/#maximum-likelihood) we used for coin flips.

The prior can matter as much as the test. If you see a doctor because you already have symptoms, and 30% of patients like you have the disease, the same positive result means an 89% chance.

## Generative classifiers

Bayes' rule doesn't care whether the evidence is a lab result or a row of features, so it can turn any description of the classes into a classifier. For each class we need to know how common it is and how likely it is to produce the features we're looking at.

With $y$ as the class and $x$ as the features, the rule reads

$$
P(y \mid x) = \frac{P(x \mid y)\, P(y)}{P(x)}.
$$

$P(y)$ is the prior, and the easiest estimate is the share of training examples in that class. $P(x \mid y)$ is our description of the class. For a given $x$ the bottom is the same number for every class, so we can skip it while comparing them. Work out $P(x \mid y)\,P(y)$ for each class and pick the largest. If you want probabilities, divide each one by their sum.

Say 30% of your mail is spam, and the word "free" appears in 40% of spam and 3% of everything else. For an email with "free" in it, spam gets $0.4 \times 0.3 = 0.12$ and normal mail gets $0.03 \times 0.7 = 0.021$. Divide by the total and the email has an 85% chance of being spam, if that one word is all you look at.

A model like this is called **generative**, because in principle you could use it to make up new examples. Pick a class according to the prior, then draw features from its description. The emails you'd get from word frequencies would be gibberish, but all we ask of the model is to tell the classes apart.

Keeping the prior separate is handy in practice. Suppose you train on equal numbers of spam and normal emails, and real mail is only 10% spam. You can put 10% in as the prior and leave the descriptions alone.

The hard part is $P(x \mid y)$, because a detailed description of a class can take far more data than we have.

## Gaussian discriminant analysis

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/naive-bayes/#gaussian-discriminant-analysis" data-from="When both classes use the same covariance" data-to="the boundary can bend.">When does describing classes with bell curves give a straight boundary?</p>
</aside>

Measurements can take any value in a range, so we can't just count how often each one turned up. Hardly any value repeats. We need a smooth curve that says which values are common in a class and which are rare, and the usual first choice is the bell curve, or **Gaussian**.

It takes two numbers, the mean $\mu$ and the standard deviation $\sigma$. The mean sets the center and $\sigma$ sets the width.

$$
P(x \mid y) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\left( -\frac{(x - \mu)^2}{2\sigma^2} \right)
$$

Strictly speaking, this is a **density**. It tells you how crowded the values are around $x$, and it can be larger than 1. Bayes' rule works the same way with densities.

A famous dataset has petal measurements for iris flowers. We took two species that are hard to tell apart, versicolor and virginica, with 50 flowers each. Versicolor petals average 4.26 cm in length and virginica petals 5.55 cm. To keep things simple, we give both curves the same width, $\sigma = 0.51$.

![Petal lengths of two iris species](/images/machine-learning-basics/18f-petal-length-curves.png)

A petal of 5 cm has a density of 0.273 under the versicolor curve and 0.437 under the virginica one. The species are equally common in this data, so the priors cancel and the probability of virginica is $0.437 / (0.273 + 0.437)$, about 62%. The answer flips at 4.91 cm, halfway between the two means.

That 50-50 prior only reflects how the flowers were collected. In a field where versicolor is four times as common, the same petal has just a 29% chance of being virginica, and the cutoff moves up to 5.18 cm.

With several features, we also have to say how they move together. Flowers with long petals tend to have wide ones. The **covariance matrix** holds the spread of every feature along with a number for each pair that says how strongly the two rise and fall together. In a plot of two features, it makes the bell's outline an ellipse that can stretch and tilt. Fitting one of these bells to each class is called **Gaussian discriminant analysis**.

![Boundaries from two kinds of covariance](/images/machine-learning-basics/18f-shared-and-separate-covariances.png)

To compare two classes, we can subtract the logs of their densities. Each log has a squared term in it, which is where a curve would come from. When both classes use the same covariance, those squared terms are identical and cancel, so the boundary is a straight line. That version is called **linear discriminant analysis**, or LDA. Give each class its own covariance and the boundary can bend. People call that one quadratic discriminant analysis, or QDA.

In [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation), the straight line gets 93.9% of the flowers right and the curved one 95.5%. On 100 flowers that's a difference of one or two, which could easily be luck. QDA has more numbers to estimate, which makes it the riskier choice when data is short. And either one can go wrong when the values don't look like a bell at all, as with incomes, where a few people earn far more than everybody else.

## The independence assumption

Describing how every feature moves with every other one gets expensive fast. With 100 features, a covariance matrix has 5,050 different numbers in it, and each class may need its own. Yes-or-no features are worse. Twenty of them can combine in over a million ways, and a full description needs a probability for each combination. Most of those you'd never see even once in the training data.

Naive Bayes gets out of this by assuming that, within a class, the features have nothing to do with each other. The probability of the whole example is then a product with one factor per feature.

$$
P(x \mid y) = P(x_1 \mid y)\, P(x_2 \mid y) \cdots P(x_d \mid y) = \prod_{j=1}^{d} P(x_j \mid y)
$$

The symbol $\prod$ means "multiply all of these", the way $\sum$ means "add". Now twenty yes-or-no features need 20 probabilities per class in place of a million. For 100 measurements, you store 100 means and 100 standard deviations. Each feature is handled alone, so training takes a single pass through the data.

The words "within a class" matter. Over all your mail, "free" and "prize" clearly go together, because both are common in spam. That's allowed. The assumption says that once you know an email is spam, seeing "free" tells you nothing more about whether "prize" is in there too. That's still false, of course. Spammers write "free prize" as a phrase. This is the **naive** part.

Flowers break the assumption too. Within each species, longer sepals come with longer petals, with a correlation of 0.75 for versicolor and 0.86 for virginica. (Sepals are the green leaves under the petals, and a correlation of 1 would put every flower exactly on a line.)

![Naive Bayes on two related measurements](/images/machine-learning-basics/18f-independence-on-iris.png)

Naive Bayes can't tilt its ellipses, so it imagines flowers in corners where there are none. The boundary ends up sloping the wrong way, and accuracy in cross validation drops from 93.7% to 86.0%. We picked these two measurements because they make it look bad. Still, 86% is a lot better than guessing. To pick the right class, the model only needs the right class to come out ahead, and a badly wrong description can manage that.

## Word count models

Text is where naive Bayes made its name. A vocabulary can have tens of thousands of words, and any one email uses only a few of them, so a model that has to learn how words combine quickly runs out of examples. Giving each word its own probability is about as much as a small collection can support.

The **multinomial** version treats an email as a bag of words. It ignores the order and keeps the counts. To describe spam, pour all the spam emails together and measure what share of the words each one makes up. If "free" is 2% of all the words in spam, then $P(\text{free} \mid \text{spam}) = 0.02$. An email's probability is the product over its words, and a word that appears three times is multiplied in three times.

The **Bernoulli** version only asks whether each word appears. For every word in the vocabulary, it stores the share of spam emails that contain it. Words that are missing count as evidence as well. If most of your normal mail contains your name, an email without it looks a little more like spam. Short messages often suit this version. With longer ones, how often a word appears usually tells you something, so the multinomial one tends to do better.

Both versions multiply a lot of small numbers, and computers handle that badly. A hundred words with probability 0.0001 each should give $10^{-400}$, but ordinary floating-point numbers can't go that low and the result is stored as 0. If every class gets 0, there's nothing left to compare. Logarithms fix this, just as they did for [cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy). The product turns into a sum, and the class with the largest sum is still the winner.

$$
\log P(y) + \sum_{j=1}^{d} x_j \log P(\text{word } j \mid y)
$$

This is the multinomial score for class $y$, and $x_j$ is the number of times word $j$ appears in the email. Adding up logs for a hundred rare words gives something like −921, which is no trouble to store.

For two classes, subtract one score from the other. Each word then adds a fixed amount every time it appears, positive if it's more common in spam and negative if it's more common in normal mail. That's a weighted sum plus an intercept, the same form as the score $z$ in logistic regression.

## Additive smoothing

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/naive-bayes/#additive-smoothing" data-from="A single zero wipes out the whole product" data-to="however strong the other evidence is.">What happens when an email contains a word the model never saw in spam?</p>
</aside>

Counting has a blind spot. A word that never showed up in the spam we collected gets a probability of zero, as if no spammer could ever use it. All we really know is that we haven't seen it yet.

A single zero wipes out the whole product, however strong the other evidence is. Spammers could get past the filter by adding one word that your spam collection happens to lack.

**Additive smoothing** pretends we saw every word a few more times than we did. Let $c_j$ be the count of word $j$ in a class, $N$ the total number of words in that class and $V$ the size of the vocabulary. We add a small number $\alpha$ to each count.

$$
P(\text{word } j \mid y) = \frac{c_j + \alpha}{N + \alpha V}
$$

The bottom grows by $\alpha V$ because we've added $\alpha$ for each of the $V$ words, and that keeps the probabilities adding up to 1. With $\alpha = 1$ this is often called Laplace smoothing. In a large vocabulary that can be too much, because all those pretend words start to outnumber the real ones. People often try smaller values and choose one on [validation data](/tutorials/machine-learning-basics/generalization/#validation-sets). The Bernoulli model uses a slightly different formula, since it counts emails instead of words.

Smoothing matters most for rare words. Adding 1 to a count of 5,000 changes almost nothing, while going from 0 to 1 turns "impossible" into "unlikely". A word that appears in neither class is usually just skipped.

### Practice: A small spam filter

Everything a small filter needs to know fits in one table. We made up ten training emails with a vocabulary of five words. Four of the emails are spam and six are normal, so the priors are 0.4 and 0.6. The table counts how often each word appears.

| | free | prize | now | lunch | meeting | Total |
| --- | --- | --- | --- | --- | --- | --- |
| **Spam** | 3 | 2 | 1 | 0 | 0 | 6 |
| **Normal** | 0 | 0 | 2 | 2 | 2 | 6 |

A new email says "free lunch now".

<details class="cm-steps not-content" data-walkthrough="a-small-spam-filter">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Scoring "free lunch now"</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How smoothed word counts turn into a probability of spam.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>Without smoothing, both classes score zero. "Lunch" never appears in spam, and "free" never appears in normal mail.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>Smoothing with α = 1 adds 1 to every count, and each total becomes 6 + 5 = 11.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>In spam, the three words now have probabilities 4/11, 1/11 and 2/11. Multiplying them together and then by the prior 0.4 gives about 0.00240.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>In normal mail they have probabilities 1/11, 3/11 and 3/11. With the prior 0.6, the product is about 0.00406.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>The probability of spam is 0.00240 / (0.00240 + 0.00406) ≈ 37%, so the email goes to the inbox.</div></li>
</ol>
</details>

The filter gives that email a 37% chance of being spam, so it goes to the inbox. Swap "lunch" for "prize" and the chance jumps to 84%. The same filter in NumPy adds logs, as a real one would.

```python
import numpy as np

words = ["free", "prize", "now", "lunch", "meeting"]
counts = np.array([[3, 2, 1, 0, 0],     # spam
                   [0, 0, 2, 2, 2]])    # normal
prior = np.array([0.4, 0.6])

smoothed = counts + 1
log_p = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))

def spam_probability(email):
    x = np.array([email.split().count(word) for word in words])
    score = np.log(prior) + log_p @ x
    score = np.exp(score - score.max())     # the largest becomes 1, so they can't all be 0
    return score[0] / score.sum()

print(spam_probability("free lunch now").round(2))    # 0.37
print(spam_probability("free prize now").round(2))    # 0.84
```

The pretend counts act like a prior, this time on the word probabilities. Before seeing any email we believe all words are equally common, and the data gradually talks us out of it.

<details class="cm-collapse" id="ridge-and-lasso-as-prior-beliefs">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Ridge and lasso as prior beliefs</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Bayes' rule also works on the weights of a model. Before looking at data, we might believe that most weights are close to zero. Combining that prior with the likelihood gives a posterior over weights, and we can pick the weights where it's highest. This is called the **maximum a posteriori** estimate, or MAP.

Take linear regression with Gaussian noise of standard deviation $\sigma$, and give each weight a Gaussian prior centered at zero with standard deviation $\tau$. Minus the log of the posterior is, up to a constant,

$$
\frac{1}{2\sigma^2} \sum_{i=1}^{n} \left( y^{(i)} - \hat{y}^{(i)} \right)^2 + \frac{1}{2\tau^2} \sum_{j=1}^{d} w_j^2.
$$

Multiply by $2\sigma^2$ and you have the sum of squared errors plus $\lambda \sum_j w_j^2$ with $\lambda = \sigma^2 / \tau^2$. That's [ridge regression](/tutorials/machine-learning-basics/generalization/#ridge-regression). Noisy data and a firm belief in small weights both call for a larger penalty.

For [lasso](/tutorials/machine-learning-basics/generalization/#lasso), use a Laplace prior, which has a sharp peak at zero. Its density is proportional to $e^{-|w_j| / s}$, where $s$ sets the width. The same steps give a penalty of $\lambda \sum_j |w_j|$ with $\lambda = 2\sigma^2 / s$.

You may hear that lasso believes many weights are exactly zero. The Laplace prior doesn't go that far. It favors values near zero, but the chance of hitting zero exactly is nil. The exact zeros appear because we report only the highest point of the posterior, and the peak in the prior often puts that point at zero.

</details>

## Overconfident probabilities

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/naive-bayes/#overconfident-probabilities" data-from="Counting the same evidence again" data-to="pushes the probability further toward the side it was already on.">Why can naive Bayes pick the right class and still give a poor probability?</p>
</aside>

Features that say the same thing should count once. Naive Bayes can't tell that they're related, so it treats each one as fresh evidence and grows surer than it has any right to be.

It's like hearing a rumor from five friends who all got it from the same person. Suppose a word is four times as common in spam as in normal mail, and the priors are equal. Seeing it gives an 80% chance of spam. Now suppose the word always comes as part of a fixed phrase, and the other words in the phrase are just as lopsided.

| Words in the phrase | Probability the model gives | What the evidence supports |
| --- | --- | --- |
| 1 | 80% | 80% |
| 2 | 94.1% | 80% |
| 3 | 98.5% | 80% |
| 5 | 99.9% | 80% |

Counting the same evidence again usually pushes the probability further toward the side it was already on. The predicted class often survives, and so does much of the ranking. Problems start when the repeated evidence points one way and several separate clues point the other. Then the phrase can outvote them.

We can see this on images, where neighboring pixels tend to be dark together. We took the [handwritten digits](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 4, kept only the 3s and the 8s, and turned each pixel into "ink" or "no ink". A Bernoulli naive Bayes and a logistic regression were both scored by cross validation on the 357 images.

| | Naive Bayes | Logistic regression |
| --- | --- | --- |
| Accuracy | 96.1% | 96.6% |
| AUC | 0.991 | 0.995 |
| Images given over 99% confidence | 304 | 172 |
| Highest confidence on a wrong answer | 99.996% | 95.3% |

Judged by accuracy or [AUC](/tutorials/machine-learning-basics/classification-metrics/#roc-curves), they're nearly the same. But on one of its 14 mistakes, naive Bayes was 99.996% sure. If it meant that, it would be wrong about once in 25,000 such cases, and it had only 357 images to go wrong on.

So use the ranking if you like, and be suspicious of the probability. If a decision depends on the number itself, [check the calibration](/tutorials/machine-learning-basics/classification-metrics/#calibration) on held-out data first. Platt scaling can repair a lot of this.

## Generative and discriminative models

Naive Bayes and logistic regression can end up with the same kind of linear score, and still they often disagree, because they choose the weights for different reasons. Naive Bayes sets a word's weight from how often it turns up in each class, without checking which words turn up together. Logistic regression adjusts all its weights together, until the predicted labels fit as well as possible. When two words always appear together, it can split the credit between them.

Models that go straight for $P(y \mid x)$, as logistic regression does, are called **discriminative**. They assume less about the data, and in return they usually need more of it before they settle down. A generative model's assumptions make up for having few examples. That's a good deal while the assumptions are roughly right. Once there's plenty of data, a wrong assumption is just a source of error that won't go away.

To test this, we made up emails from a vocabulary of 100 words. In the first version, the words in each class really are independent. In the second, 40 of them come in four groups of ten that tend to show up together, while each word stays as common as it was. We trained logistic regression with almost no penalty, and again with a [ridge penalty](/tutorials/machine-learning-basics/generalization/#ridge-regression) chosen by cross validation.

![Naive Bayes and logistic regression as data grows](/images/machine-learning-basics/18f-error-by-training-size.png)

With independent words, naive Bayes learns fastest. After 250 emails its error is 19.8%, against 26.3% for logistic regression without much of a penalty. All three end up around 16%. The tuned penalty closes most of that early gap, with 21.4% at 250 emails. Holding the weights down is another way to cope with too few examples.

Once the words come in phrases, the tuned logistic regression is ahead at every size we tried. With 4,000 emails its error is 13.4%, and naive Bayes is at 14.8%. More emails don't cure that, because it goes on counting each phrase several times over. The two panels are separate problems of different difficulty, so their error rates can't be compared with each other.

Real data doesn't always give naive Bayes its early lead. When we trained on just ten of the 3s and 8s, the two models were level, at about 9.5% error. With 200 images, logistic regression was down to 2.6% and naive Bayes had stopped at 4.4%.

If you have enough labeled data, logistic regression is usually the better bet, and its probabilities tend to be more believable. Naive Bayes makes sense when labels are scarce, when there are a great many features, or when the model has to be updated all the time, since learning from a new email only means adding to some counts. It copes well with gaps, too. If a measurement is missing for reasons unrelated to its value, you leave its factor out of the product. Logistic regression needs some number to put there.

## Key takeaways

- Bayes' rule combines how common a class is with how well it explains the evidence. When the class is rare, even a good test can be wrong about most of the cases it flags.
- A generative classifier describes each class and picks the one that best accounts for a new example, with the prior taken into account.
- Bell curves are a common choice for measurements. If the classes share a covariance matrix the boundary is a straight line, and separate ones let it curve.
- Naive Bayes treats features as independent within each class, so it needs only a few numbers per feature. The assumption is usually false.
- Smoothing keeps a word we haven't seen yet from forcing the whole probability to zero.
- Related features get counted as separate evidence. Expect a decent ranking and probabilities that are too close to 0 or 1.
- Strong assumptions help most when data is scarce. As it grows, logistic regression usually catches up and passes naive Bayes.

Logistic regression and naive Bayes both let every training example shape the boundary, including the ones that were never in doubt. The next chapter asks what happens if only the closest calls get a say.
