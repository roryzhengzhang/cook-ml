---
title: "Learning From Data"
description: "How a program can learn from examples: features and labels, nearest neighbors, feature scaling, loss functions, baselines, and training and test sets."
sidebar:
  order: 2
  label: "Learning From Data"
lastUpdated: 2026-12-29
---

In [Probability and Statistics](/tutorials/machine-learning-basics/probability-and-statistics/), we used a sample to estimate something about a whole group, such as the average. Machine learning also starts from a sample, but uses it to make a prediction about each new case. From the size, age and rent of many apartments, for example, a model can learn to predict the rent of another one.

To do that, we have to decide what to record about each case, what makes two cases similar, and how to score a wrong prediction. We also have to test the model on cases it has never seen, because it could get every old one right just by memorizing the answers.

This chapter works through those decisions with nearest neighbors, a simple method that predicts a new case by looking up the most similar old ones. Most of them come up again with the models in later chapters.

## Rules and examples

Most programs follow rules that somebody wrote down. This works well when the rules are known. Sales tax is a good case, since the law says what to charge and the code just has to do it.

Other tasks are easy for people and very hard to write rules for. For example, a spam filter could start by blocking any email that says "free money". Spammers switch to "fr3e money", so you add another rule. Then your bank writes to say it will never offer you free money, and the filter throws that away too. Every rule you add needs a few exceptions, and before long nobody can keep track of them all.

**Machine learning starts from examples instead.** You collect emails that people have already marked as spam or not spam, and a program works out which patterns separate the two. When spammers change their habits, you can collect newer emails and run it again.

The program can only pick up what the examples show. For example, if your collection has no fake delivery notices, the filter has had no chance to learn what one looks like. Learning from examples isn't always the way to go, either. When a rule is short and known, just write it down.

## Features and labels

Before a program can learn from past cases, each case has to be written down in the same form. For example, suppose we want to predict the monthly rent of an apartment. We can put past rentals in a table, with one row for each apartment and columns for its size, its age and the rent it went for.

<div id="rent-table"></div>

| Apartment | Size (sq ft) | Age (years) | Monthly rent |
| --- | --- | --- | --- |
| A | 740 | 45 | \$1,500 |
| B | 760 | 40 | \$1,600 |
| C | 700 | 8 | \$2,000 |
| D | 810 | 5 | \$2,200 |
| E | 500 | 15 | \$1,500 |
| F | 1,000 | 25 | \$2,400 |

Each row is one **example**. The columns we use to make a prediction, here size and age, are called **features**. The column we want to predict is the **label**, or target.

In formulas, $x$ stands for the features of one example and $y$ for its label. Apartment A has $x = (740, 45)$ and $y = 1500$. A prediction gets a hat, so $\hat{y}$ is our guess at $y$. A **model** is a function that turns $x$ into $\hat{y}$, which we can write as $\hat{y} = f(x)$.

Someone has to choose the features, and the model can only use what they record. A and B are about the same size as C, yet they rent for hundreds of dollars less. Size can't explain that gap, but age gives a likely reason. A and B are at least 40 years old, while C is only 8. Plenty of other things affect the rent and aren't in the table at all, such as a nice view or a noisy bar downstairs. That's why two apartments of the same size and age can still rent for different amounts.

A feature is also no use if we won't know its value when we need the prediction. For example, that rules out the number of days a listing stayed online. It might say a lot about the rent, but for a new listing that number doesn't exist yet.

## Types of learning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#types-of-learning" data-from="Learning from them is called" data-to="with no right answers to learn from.">What is the difference between supervised and unsupervised learning?</p>
</aside>

Learning problems differ in what the program has to learn from. Often we already have labels for our old cases, like the rents in the [rent table](#rent-table). Learning from them is called **supervised learning**.

There are two main kinds of supervised learning. In **regression**, the model predicts an amount, so a guess can be close or far off. Examples include the rent of an apartment, tomorrow's temperature and the number of minutes a delivery will take. **Classification** means picking a category from a fixed list. For example, a spam filter chooses between spam and not spam, and a photo app might decide whether a picture shows a cat, a dog or a rabbit.

A label can be a number and still name a category, such as a postal code. The code 90211 comes right after 90210, but it isn't "one more" of anything, and a guess that lands between two codes is useless. The digits are names for places, so this is classification.

Sometimes there are no labels at all. In **unsupervised learning**, the model gets only the features and looks for structure in them, with no right answers to learn from. For example, a shop may know how often each customer visits and how much they spend, without anyone having sorted those customers into types.

The most common kind is **clustering**, which puts similar cases into the same group. The shop might find one group that comes every week for a few items and another that comes twice a year and spends a lot. News sites use clustering too, to gather articles about the same event. Nobody tells the program what the groups are, so it's up to us to look at them and decide what they mean.

![Three types of learning problem](/images/machine-learning-basics/18a-types-of-learning.png)

The first plot in the figure shows regression, where the line gives a predicted rent for any size. The second shows classification, and its line separates the messages that look like spam from the ones that don't.

Three groups look obvious in the last plot because we made the data that way. With real customers, two people could reasonably disagree about how many there are, and there'd be no answer key to settle it.

In **reinforcement learning**, a program tries actions and learns from the rewards that follow. A chess program, for example, might play thousands of games against itself and get a reward only when it wins. Reinforcement learning has [a tutorial of its own](/tutorials/rl-fundamentals/).

Here is how they compare.

<table>
<thead>
<tr><th>Type of learning</th><th>Learns from</th><th>Task</th><th>Output</th><th>Example</th></tr>
</thead>
<tbody>
<tr><td rowspan="2">Supervised</td><td rowspan="2">Cases with labels</td><td>Regression</td><td>An amount</td><td>Rent of an apartment</td></tr>
<tr><td>Classification</td><td>A category</td><td>Spam or not spam</td></tr>
<tr><td>Unsupervised</td><td>Cases without labels</td><td>Clustering</td><td>Groups of similar cases</td><td>Types of customers</td></tr>
<tr><td>Reinforcement</td><td>Rewards for its actions</td><td>Decision making</td><td>The next action</td><td>A move in a game</td></tr>
</tbody>
</table>

The rest of this chapter stays with supervised learning, and with regression in particular.

## Nearest neighbors

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#nearest-neighbors" data-from="Most methods have a" data-to="millions of rows.">Why is k-nearest neighbors cheap to train but slow to predict?</p>
</aside>

Let's start with one of the simplest ways to learn from labeled examples. Similar cases tend to have similar answers, so we can predict a new case by looking up old ones that resemble it. The **nearest neighbors** method finds the few examples closest to the new one and averages their labels. In classification the labels are categories, which can't be averaged, so the neighbors vote and the new case gets the most common label among them. For example, if three of the five emails most similar to a new one are spam, we predict that the new one is spam too.

The number of examples we look up is written $k$, which is why the method is often called k-nearest neighbors, or KNN. The prediction is

$$
\hat{y} = \frac{1}{k} \sum_{i \in N_k(x)} y_i
$$

where $N_k(x)$ is the set of the $k$ examples closest to $x$. The sum adds up their labels, and dividing by $k$ gives the average.

To find the closest examples, we need a way to measure how far apart two cases are. With one feature, we can take the difference. With two, we can treat size and age as positions on a map and measure the straight line between the points, which is called the **Euclidean distance**. For a new apartment $x$ and an old one $x'$,

$$
d(x, x') = \sqrt{(x_1 - x'_1)^2 + (x_2 - x'_2)^2}
$$

where $x_1$ is the size and $x_2$ is the age. A third feature would add a third squared difference under the root.

Most methods have a **training** step, where they go through the examples ahead of time and adjust themselves to fit. KNN skips that step. It keeps the table and does all the work when a question comes in. That makes it easy to set up, but each prediction has to measure the distance to every stored example, which gets slow when the table has millions of rows. The next chapter goes the other way and squeezes the whole table into a few numbers.

Let's use the [rent table](#rent-table) to price an apartment that isn't in it. Ours has 750 square feet and is 5 years old. We'll take $k = 3$ and look only at size to begin with. The three closest are A with 740 square feet, B with 760 and C with 700. They rent for \$1,500, \$1,600 and \$2,000, so our prediction is the average, \$1,700.

That guess is probably too low, because A and B are 45 and 40 years old and ours is only 5. Newer apartments in the table tend to cost more for their size. C, for example, is smaller than ours but only 8 years old, and it already rents for \$2,000. To make a better guess, the distance has to take age into account as well.

## Feature scaling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#feature-scaling" data-from="Distance adds up differences" data-to="the feature whose values are more spread out usually wins.">Why do distance-based methods need feature scaling?</p>
</aside>

Distance adds up differences without knowing what the numbers mean or what units they're in. For example, a gap of 40 square feet and a gap of 40 years count the same, even though the first is the size of a large closet and the second is most of a building's life. The units we happen to choose matter too. If we recorded age in months, every age gap would become 12 times larger and age would suddenly count for much more, though nothing about the apartments has changed.

So unless we put the features on a similar scale, the feature whose values are more spread out usually wins. The others are still in the formula, but they have little effect on which neighbors come out closest.

In our table, sizes differ by hundreds and ages only by tens. Compare two of the apartments with ours. B is about the right size but 35 years older, and its distance is

$$
\sqrt{10^2 + 35^2} \approx 36.4.
$$

D is exactly as old as ours and 60 square feet larger, so its distance is 60. By this measure, 35 years matter less than 60 square feet, about the size of a small bathroom. B still counts as closer than D. The three nearest are A, B and C again, and the prediction stays at \$1,700. We gave the model a useful feature and it made no difference.

**Feature scaling** puts the features on a similar footing before we measure anything. One simple way is to divide each feature by its range, the largest value in the table minus the smallest. A gap between two apartments then becomes a fraction of that range, whatever units we started with.

$$
x_{\text{scaled}} = \frac{x}{x_{\max} - x_{\min}}
$$

Sizes run from 500 to 1,000, a range of 500. Ages run from 5 to 45, a range of 40. B's 10 square feet now count as $10/500 = 0.02$, and its 35 years count as $35/40 = 0.875$. The distance formula stays the same, and it gives B a distance of about 0.88. Here is what happens to all six.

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

Another common choice is **standardization**, which subtracts a feature's mean and divides by its [standard deviation](/tutorials/machine-learning-basics/probability-and-statistics/#variance-and-standard-deviation). It reacts less to one extreme value, because the standard deviation uses every row and the range uses only the two most extreme ones. For example, in a table with hundreds of rows, one 6,000-square-foot penthouse changes the standard deviation less than it changes the range. Either way, scaling is a decision about what counts as similar. Dividing by the range says that the full spread in age matters as much as the full spread in size, and that may or may not be true of rents in your city.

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

Our apartment is divided by the same ranges as the ones in the table. If it were divided by something else, the same size would turn into two different numbers and the distances would mean nothing.

## Loss functions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#loss-functions" data-from="The two disagree most about large misses." data-to="every extra minute costs about the same.">When would you choose absolute error over squared error?</p>
</aside>

No model gets every prediction right, so we need a way to measure how far off it is. A **loss function** compares a prediction with the true label and gives a number called the loss. The loss is zero for a perfect prediction and usually grows as the prediction gets worse. Averaging it over many cases gives one score for the whole model, which lets us compare models. Many models also learn by adjusting themselves to make that average as small as possible.

Two losses are especially common in regression. **Absolute error**, also called **L1 loss**, is the distance between the prediction and the label. **Squared error**, also called **L2 loss**, is that distance multiplied by itself.

$$
\text{absolute error} = |y - \hat{y}| \qquad \text{squared error} = (y - \hat{y})^2
$$

Averaged over many cases, they become the [**mean absolute error**](/tutorials/machine-learning-basics/linear-regression/#mean-absolute-error) (MAE) and the [**mean squared error**](/tutorials/machine-learning-basics/linear-regression/#least-squares) (MSE).

The two disagree most about large misses. For example, suppose one rent prediction is off by \$100 and another by \$300. By absolute error the second mistake is three times as bad. Square the misses, though, and it's nine times as bad, 90,000 against 10,000. Training on squared error therefore favors a model that avoids a few huge misses, even if many of its ordinary predictions get slightly worse.

Which one is right depends on what a mistake costs you. For example, if you have a flight to catch, being an hour late might be far worse than being ten minutes late six times. Squared error fits that case, because one 60-minute delay counts as 3,600 and six 10-minute delays add up to only 600. Absolute error makes more sense when every extra minute costs about the same.

In classification, the labels are categories, so there's no distance to measure between a prediction and the right answer. The simplest loss, called **zero-one loss**, is 0 for a correct prediction and 1 for a wrong one.

$$
\text{zero-one loss} = \begin{cases} 0 & \text{if } \hat{y} = y \\ 1 & \text{if } \hat{y} \ne y \end{cases}
$$

Its average over many cases is the **error rate**, the share of predictions that were wrong. For example, a spam filter that mislabels 5 out of 100 emails has an error rate of 5%.

## Baselines

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#baselines" data-from="The number alone can&#x27;t tell us" data-to="learned from the features.">Why should you compare a model with a simple baseline?</p>
</aside>

Once we've measured a model's error, we still need to know whether it's any good. The number alone can't tell us, because some problems are much harder to predict than others, and the same error can be excellent on one and poor on another. The error can also be low just because the labels don't vary much, even if the model has learned nothing useful. Comparing the model with a very simple prediction shows how much it has really learned from the features.

A **baseline** is a simple prediction that a real model ought to beat. A realistic one is what people would do without machine learning. For rents, for example, it could be the average rent of apartments of a similar size in the same neighborhood. For a spam filter, it could be a few hand-written rules, such as blocking known spam senders and emails that contain certain phrases. Rules like these tend to produce more [false positives](/tutorials/machine-learning-basics/evaluation-metrics/#the-confusion-matrix), which are normal emails marked as spam. A trained filter should do better than that.

The simplest baseline ignores the features and gives every case the same answer, such as one rent for every apartment or "not spam" for every email. It's worth checking too, because it can be surprisingly hard to beat. If 95% of emails aren't spam, for instance, calling every email fine is already right 95% of the time.

If a baseline predicts the same number for every case, the best number to use depends on how we measure the error. The mean of the labels gives the lowest squared error, and the median gives the lowest absolute error. For example, suppose a restaurant's last three deliveries took 20, 25 and 60 minutes, and its app shows every customer the same estimate. To keep the squared error as low as possible, the app should show the mean, 35 minutes. For absolute error, it should show the median, 25 minutes.

![Best constant prediction under two losses](/images/machine-learning-basics/18a-best-constant-predictions.png)

As shown in the figure, the squared error is lowest at the mean (left panel) and the absolute error is lowest at the median (right panel). The same is true for any list of numbers. The two differ here because of the 60-minute delivery. With a guess of 25 it's a 35-minute miss, and squaring makes that so large that raising the guess lowers the total. Under absolute error, moving the guess up by a minute helps with one delivery and hurts with two, so the best guess stays at 25.

## Training and test sets

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets" data-from="Checking it on the examples it learned from" data-to="the error is zero.">Why can&#x27;t you judge a model by its training error?</p>
</aside>

We want a model that does well on cases it hasn't seen. Checking it on the examples it learned from can't tell us that, because it may simply remember them.

A model that only memorizes can look perfect. Nearest neighbors with $k = 1$ does exactly that. For example, ask it about apartment A, which is already in the table. Its nearest neighbor is itself, so the model reads back A's own rent and the error is zero. The same goes for every other row, as long as no two apartments with the same features have different rents.

To find out how it does on new cases, we hide some of the data. The examples the model learns from are the **training set**. The ones we hold back are the **test set**, and the model sees them only when we want to know how good it is. Training error and test error use the same formula, the average loss over $n$ examples, and differ only in which examples go into it:

$$
\text{error} = \frac{1}{n} \sum_{i=1}^{n} \text{loss}\left(y_i, \hat{y}_i\right)
$$

When training error is far below test error, the model has probably memorized much of its training data.

The gap between the two errors is easier to see with more data, so we made up 200 apartments. Rent rises with size, and then a random amount is added or taken away, standing in for everything size doesn't tell us. The model learns from 150 apartments and is tested on the other 50.

![Training and test error for nearest neighbors](/images/machine-learning-basics/18a-training-and-test-error.png)

| Neighbors | Training error | Test error |
| --- | --- | --- |
| 1 | \$0 | \$181 |
| 12 | \$143 | \$145 |
| 150 | \$278 | \$238 |

These are mean absolute errors. With one neighbor, the prediction jumps up and down to hit every training point, including the random part of each rent. That part won't repeat for a new apartment, so the zero turns into \$181. Averaging 12 neighbors smooths much of it out. With all 150, every apartment gets the same prediction, which is just the [mean baseline](#baselines). Its test error is lower than its training error only because the 50 test apartments happen to have rents closer to the average.

Even the best of these models is off by about \$145. We know why, since we added the randomness ourselves. It moves a typical rent by about \$144, and size can't predict any of it. With real data nobody tells you where that floor is.

The split itself needs some care. Shuffling the rows first is usually enough. For example, if the data is sorted by price and you hold back the last quarter without shuffling, you end up testing on nothing but expensive apartments. When the job is to predict the future, it makes more sense to train on older data and test on newer data. Watch out for apartments listed twice, too. Both copies belong on the same side, or the model gets to peek at the answer.

We also have to be careful with the table we just made, because it makes 12 neighbors look like a good choice. If we pick 12 because it did well on the test set, some of that good result may be luck with those 50 apartments. The score then tends to look better than the model really is, so it's no longer a fair check. Chapter 4 deals with this by setting aside a third group of examples just for making choices.

## Key takeaways

- Machine learning finds patterns in examples. It helps most when a task is hard to write down as rules, and it can't learn what the examples leave out.
- Features are what we know about a case, and the label is what we want to predict. Rent is an amount, so predicting it is regression. Sorting email into spam and everything else is classification.
- Nearest neighbors predicts by averaging the labels of the $k$ most similar examples. Scaling the features changes which examples count as similar.
- Squared error punishes large misses much more than absolute error does. That's why its best single guess is the mean, which gets pulled toward extreme values. Absolute error settles on the median.
- A model should beat a simple baseline before we trust it.
- Training error can be zero for a model that has only memorized its data. A test set the model has never seen gives a fairer picture.
