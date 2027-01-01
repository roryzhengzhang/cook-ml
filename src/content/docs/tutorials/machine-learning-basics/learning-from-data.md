---
title: "Learning From Data"
description: "How a program can learn from examples: features and labels, nearest neighbors, feature scaling, loss functions, baselines, and training and test sets."
sidebar:
  order: 1
  label: "Learning From Data"
lastUpdated: 2026-12-29
---

Many useful predictions depend on patterns that nobody can fully spell out. People pick them up from experience, by seeing enough past cases to judge a new one. Machine learning gives a program a way to do the same with data.

Before a program can learn this way, we have to decide what to record about each case, what makes two cases similar, and how to score a wrong prediction. Then we have to find out whether it does well on cases it has never seen. That last part matters most, since we already know how the old cases turned out.

This chapter works through those decisions with nearest neighbors, a method simple enough to run by hand. It predicts a new case by looking up the most similar old ones. Later chapters use more powerful models, but the same decisions come up every time.

## Rules and examples

Most programs follow rules that somebody wrote down. This works well when the rules are known. Sales tax is a good case, since the law says what to charge and the code just has to do it.

Other tasks are easy for people and very hard to write rules for. For example, a spam filter could start by blocking any email that says "free money". Spammers switch to "fr3e money", so you add another rule. Then your bank writes to say it will never offer you free money, and the filter throws that away too. The list of rules keeps growing, and so does the list of exceptions.

**Machine learning** starts from examples instead. You collect emails that people have already marked as spam or not spam, and a program works out which patterns separate the two. When spammers change their habits, you can collect newer emails and run it again.

The program can only pick up what the examples show. If your collection has no fake delivery notices, the filter has had no chance to learn what one looks like. When a rule is short and known, writing it down is still the better choice.

## Features and labels

Before a program can learn from past cases, each case has to be written down in the same form. For apartments, a table does the job.

| Apartment | Size (sq ft) | Age (years) | Monthly rent |
| --- | --- | --- | --- |
| A | 740 | 45 | \$1,500 |
| B | 760 | 40 | \$1,600 |
| C | 700 | 8 | \$2,000 |
| D | 810 | 5 | \$2,200 |
| E | 500 | 15 | \$1,500 |
| F | 1,000 | 25 | \$2,400 |

Each row is one **example**. The columns we use to make a prediction, here size and age, are called **features**. The column we want to predict is the **label**, or target.

In formulas, $x$ stands for the features of one example and $y$ for its label. Apartment A has $x = (740, 45)$ and $y = 1500$. A prediction gets a hat, so $\hat{y}$ is our guess at $y$. A **model** is whatever turns $x$ into $\hat{y}$.

Someone has to choose the features, and the choice matters a lot. A and B are about the same size as C, yet they rent for hundreds of dollars less. With size alone there would be no way to explain that. Age helps. The table still says nothing about the view or the noisy bar downstairs, so two apartments of the same size and age could still rent for different amounts.

A feature is also no use if we won't know its value when we need the prediction. The number of days a listing stayed online might say a lot about the rent, but for a new listing that number doesn't exist yet.

## Types of learning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#types-of-learning" data-from="A label can be a number and still name a category." data-to="so this is classification.">Is predicting a postal code from a photo of an envelope a regression problem?</p>
</aside>

The kind of answer we want decides which methods we can use and how we judge them.

Often we already have labels for our old cases, like the rents in the table above. Learning from them is called **supervised learning**. Rent is an amount, so guessing it is a **regression** problem. With spam the answer isn't an amount at all. You're just picking a category, and that's **classification**.

A label can be a number and still name a category. The postal code 90211 comes right after 90210, but it isn't "one more" of anything, and a guess that lands between two codes is useless. The digits are names for places, so this is classification.

Sometimes there are no labels at all. A shop may know how often each customer visits and how much they spend, without anyone having sorted those customers into types. Looking for structure in data like this is **unsupervised learning**. One common version is **clustering**, where the program looks for groups of similar customers.

![Three types of learning problem](/images/machine-learning-basics/18a-types-of-learning.png)

In the first plot, the line gives a predicted rent for any size. The line in the second plot separates the messages that look like spam from the ones that don't.

Clusters come with no right answers to check against. Three groups look obvious in the last plot because we made the data that way. With real customers, two people could reasonably disagree about how many groups there are.

In **reinforcement learning**, a program tries actions and learns from the rewards that follow. It has [a tutorial of its own](/tutorials/rl-for-llm-agents/). This chapter stays with supervised learning, and with regression in particular.

## Nearest neighbors

If similar cases tend to have similar answers, we can predict a new case by looking up old ones. The **nearest neighbors** method finds the few examples closest to the new one and averages their labels. For classification, those examples vote instead.

The number of examples we look up is written $k$, which is why the method is often called k-nearest neighbors, or KNN. The prediction is

$$
\hat{y} = \frac{1}{k} \sum_{i \in N_k(x)} y_i
$$

where $N_k(x)$ is the set of the $k$ examples closest to $x$. The sum adds up their labels, and dividing by $k$ gives the average.

"Closest" needs a definition too. With one feature we can take the difference. With two, we can treat size and age as positions on a map and measure the straight line between the points, which is called the **Euclidean distance**. For a new apartment $x$ and an old one $x'$,

$$
d(x, x') = \sqrt{(x_1 - x'_1)^2 + (x_2 - x'_2)^2}
$$

where $x_1$ is the size and $x_2$ is the age. A third feature would add a third squared difference under the root.

Most methods study the examples ahead of time and adjust themselves to fit, which is called **training**. KNN skips that part. It keeps the table and does all the work when a question comes in. That makes it easy to set up, but it can get slow when the table has millions of rows. The next chapter goes the other way and squeezes the whole table into a few numbers.

### Practice: Prediction from three neighbors

The table above is enough to price an apartment that isn't in it. Ours has 750 square feet and is 5 years old. To keep the arithmetic short, this first try ignores the age.

<details class="cm-steps not-content" data-walkthrough="prediction-from-three-neighbors">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Rent from three neighbors</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How nearest neighbors turns past rents into a prediction.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The size differences are 10 for A, 10 for B, 50 for C, 60 for D, 250 for E and 250 for F.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>With k = 3, the closest apartments are A, B and C. They rent for $1,500, $1,600 and $2,000.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Their average is (1,500 + 1,600 + 2,000) / 3 = 1,700, so the predicted rent is $1,700.</div></li>
</ol>
</details>

That guess is probably too low. A and B are 45 and 40 years old, and older apartments in the table tend to be cheaper for their size. Ours is only 5.

## Feature scaling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#feature-scaling" data-from="Distance adds up differences" data-to="the feature whose values are more spread out usually wins.">Why can adding a useful feature leave a nearest neighbor prediction unchanged?</p>
</aside>

Distance adds up differences without knowing what the numbers mean. Forty square feet and forty years count the same, though one is a large closet and the other is most of a building's life. Unless we step in, the feature whose values are more spread out usually wins.

In our table, sizes differ by hundreds and ages only by tens. Compare two of the apartments with ours. B is about the right size but 35 years older, and its distance is

$$
\sqrt{10^2 + 35^2} \approx 36.4.
$$

D is exactly as old as ours and 60 square feet larger, so its distance is 60. By this measure, 35 years matter less than 60 square feet, about the size of a small bathroom. B still counts as closer than D. The three nearest are A, B and C again, and the prediction stays at \$1,700. We gave the model a useful feature and it made no difference.

**Feature scaling** puts the features on a similar footing before we measure anything. One simple way is to divide each feature by its range in the table. Sizes run from 500 to 1,000, a range of 500. Ages run from 5 to 45, a range of 40. B's 10 square feet now count as $10/500 = 0.02$, and its 35 years count as $35/40 = 0.875$. The distance formula stays the same, and it gives B a distance of about 0.88. Here is what happens to all six.

| Apartment | Distance in raw units | Distance after scaling |
| --- | --- | --- |
| A | 41.2 | 1.00 |
| B | 36.4 | 0.88 |
| C | 50.1 | 0.13 |
| D | 60.0 | 0.12 |
| E | 250.2 | 0.56 |
| F | 250.8 | 0.71 |

![Nearest neighbors before and after scaling](/images/machine-learning-basics/18a-neighbors-before-and-after-scaling.png)

The nearest three are now D, C and E, and their average rent is \$1,900. A and B have dropped to the bottom because of their age. E is a bit of a stretch, since it is much smaller than ours. With only six rows, the third neighbor often won't be a great match.

Another common choice is **standardization**, which subtracts a feature's mean and divides by its standard deviation. In a table with hundreds of rows, one 6,000-square-foot penthouse throws it off less than it throws off the range. Either way, scaling is a decision about what counts as similar. Dividing by the range says that the full spread in age matters as much as the full spread in size, and that may or may not be true of rents in your city.

The whole method fits in a few lines of NumPy.

```python
import numpy as np

def knn_predict(X_train, y_train, x_new, k):
    distances = np.sqrt(((X_train - x_new) ** 2).sum(axis=1))
    nearest = np.argsort(distances)[:k]
    return y_train[nearest].mean()

X = np.array([[740, 45], [760, 40], [700, 8], [810, 5], [500, 15], [1000, 25]])
y = np.array([1500, 1600, 2000, 2200, 1500, 2400])
new = np.array([750, 5])

print(knn_predict(X, y, new, k=3))                  # 1700.0

feature_range = X.max(axis=0) - X.min(axis=0)       # [500, 40]
print(knn_predict(X / feature_range, y, new / feature_range, k=3))  # 1900.0
```

Our apartment is divided by the same ranges as the ones in the table. If it had its own scaling, the distances would mean nothing.

## Loss functions

To say that one model is better than another, we need to put a number on how wrong a prediction is. A **loss function** does this. It takes the prediction and the true label and returns a penalty, with zero for a perfect guess.

Two losses are used all the time in regression. **Absolute error** is the size of the miss. **Squared error** multiplies the miss by itself.

$$
\text{absolute error} = |y - \hat{y}| \qquad \text{squared error} = (y - \hat{y})^2
$$

The two disagree most about large misses. For example, suppose one rent prediction is off by \$100 and another by \$300. By absolute error the second mistake is three times as bad. Square the misses, though, and it's nine times as bad, 90,000 against 10,000. A model trained on squared error will go to some trouble to avoid a few huge misses, even if that makes many of its ordinary predictions slightly worse.

Which one is right depends on what a mistake costs you. Being an hour late might be far worse than being ten minutes late six times, say because you miss a flight. Squared error is closer to how you'd feel about that. Absolute error makes more sense when every extra minute costs about the same.

Classification needs something else, because "spam" minus "not spam" means nothing. The simplest choice is to count 1 for a wrong answer and 0 for a right one. Averaged over many emails, that gives the share the model got wrong.

## Baselines

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#baselines" data-from="An average error of $150 a month" data-to="has learned very little.">Is an average error of $150 good?</p>
</aside>

An error means little until there is something to compare it with. An average error of \$150 a month sounds decent. If you could get \$155 by quoting the same rent for every apartment in the city, though, your model has learned very little.

A **baseline** is a simple prediction that a real model ought to beat. With rents, that usually means ignoring the features and predicting the same number every time. A spam filter has an even lazier option, which is to call every email fine. If 95% of them are, it's already right 95% of the time.

Predicting one number for everything still leaves the question of which number, and that depends on the loss.

### Practice: Mean and median baselines

The mean and the median are the two natural candidates for a single guess, and each one suits a different loss. Say a restaurant's last three deliveries took 20, 25 and 60 minutes, and its app shows every customer the same estimate.

<details class="cm-steps not-content" data-walkthrough="mean-and-median-baselines">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> One estimate for three deliveries</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the choice of loss changes the best single prediction.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The mean is (20 + 25 + 60) / 3 = 35 minutes. The median, or middle value, is 25 minutes.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>A guess of 35 misses by 15, 10 and 25 minutes. The mean absolute error is 50 / 3 ≈ 16.7, and the mean squared error is (225 + 100 + 625) / 3 ≈ 316.7.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>A guess of 25 misses by 5, 0 and 35 minutes. The mean absolute error is 40 / 3 ≈ 13.3, and the mean squared error is (25 + 0 + 1,225) / 3 ≈ 416.7.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The median wins on absolute error, and the mean wins on squared error.</div></li>
</ol>
</details>

![Best constant prediction under two losses](/images/machine-learning-basics/18a-best-constant-predictions.png)

The same thing happens with any list of numbers. No single guess has a lower squared error than the mean, and none has a lower absolute error than the median. The 60-minute delivery shows why they differ. Squared error hates that 35-minute miss, so it drags the guess upward. Under absolute error, moving the guess up by a minute helps with one delivery and hurts with two, so it stays at 25.

## Training and test sets

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets" data-from="Its nearest neighbor is itself" data-to="the error is zero.">Why does a nearest neighbor model with k = 1 get a perfect score on its own training data?</p>
</aside>

We want a model that does well on cases it hasn't seen. Checking it on the examples it learned from can't tell us that, because it may simply remember them.

A model that only memorizes can look perfect. Nearest neighbors with $k = 1$ does exactly that. Ask it about apartment A, which is already in the table. Its nearest neighbor is itself, so the model reads back A's own rent and the error is zero. The same goes for every other row, as long as no two apartments with the same features have different rents.

The fix is to hide some of the data. The examples the model learns from are the **training set**. The ones we hold back are the **test set**, and the model sees them only when we want to know how good it is. When training error is far below test error, the model has probably been leaning on memory.

The gap between the two errors is easier to see with more data, so we made up 200 apartments. Rent rises with size, and then a random amount is added or taken away, standing in for everything size doesn't tell us. The model learns from 150 apartments and is tested on the other 50.

![Training and test error for nearest neighbors](/images/machine-learning-basics/18a-training-and-test-error.png)

| Neighbors | Training error | Test error |
| --- | --- | --- |
| 1 | \$0 | \$181 |
| 12 | \$143 | \$145 |
| 150 | \$278 | \$238 |

These are mean absolute errors. With one neighbor, the prediction jumps up and down to hit every training point, including the random part of each rent. That part won't repeat for a new apartment, so the zero turns into \$181. Averaging 12 neighbors smooths much of it out. With all 150, every apartment gets the same prediction, which is just the mean baseline from the last section. Its test error is lower than its training error only because the 50 test apartments happen to have rents closer to the average.

Even the best of these models is off by about \$145. We know why, since we added the randomness ourselves. It moves a typical rent by about \$144, and size can't predict any of it. With real data nobody tells you where that floor is.

The split itself needs some care. Shuffling the rows first is usually enough. If the data is sorted by price and you hold back the last quarter, you end up testing on nothing but expensive apartments. When the job is to predict the future, it makes more sense to train on older data and test on newer data. Watch out for apartments listed twice, too. Both copies belong on the same side. Otherwise the model gets to peek at the answer.

There is one more way to fool yourself, and we have just come close to it. The table makes 12 neighbors look like a good choice. If we pick 12 because it did well on the test set, then the test set helped build the model, and its score is no longer a fair check. Chapter 3 deals with this by setting aside a third group of examples just for making choices.

## Key takeaways

- Machine learning finds patterns in examples. It helps most when a task is hard to write down as rules, and it can't learn what the examples leave out.
- Features are what we know about a case, and the label is what we want to predict. Rent is an amount, so predicting it is regression. Sorting email into spam and everything else is classification.
- Nearest neighbors predicts by averaging the labels of the $k$ most similar examples. Scaling the features changes which examples count as similar.
- Squared error punishes large misses much more than absolute error does. That's why its best single guess is the mean, which gets pulled toward extreme values. Absolute error settles on the median.
- A model should beat a simple baseline before we trust it.
- Training error can be zero for a model that has only memorized its data. A test set the model has never seen gives a fairer picture.

Nearest neighbors has to carry every example around with it. The next chapter fits a line, and once that is done we can throw the table away.
