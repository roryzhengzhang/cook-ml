---
title: "Trees and Ensembles"
description: "How decision trees choose their questions, why deep trees overfit, and how bagging, random forests and gradient boosting combine many trees into one model."
sidebar:
  order: 11
  label: "Trees and Ensembles"
lastUpdated: 2026-12-31
---

A linear model works well when each feature has a steady effect of its own, but many real tables don't behave that way. Amounts sit next to categories, one column often matters only because of what another one says, and an effect can switch on all at once when a value passes some limit. For example, spending 45% of your income on debt may sink you on a modest salary and hardly matter on a very large one. A weighted sum has trouble with all of this. It gives every feature a single weight, and that weight applies everywhere.

You can help a linear model along by adding squares, interactions and one-hot columns by hand, but then you have to guess which ones are needed. A decision tree finds cutoffs and combinations by itself, by asking the data a sequence of simple questions.

A single tree is easy to read and not very accurate. Most of this chapter is about fixing the accuracy by combining many trees. On ordinary tables, those combinations are still among the hardest models to beat.

## Decision trees

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#decision-trees" data-from="The tree never adds dollars to percentages." data-to="leaves the same training examples on each side.">Why doesn&#x27;t a decision tree need feature scaling?</p>
</aside>

A loan officer might look at income first, and ask about debts only when the income is on the low side. A **decision tree** makes predictions in the same way. It starts with one yes-or-no question about one feature, and the answer decides which question comes next. When the questions run out, you have a prediction.

Loans suit this well. We made up 300 past loans with the applicant's income, the share of that income already going to debt payments, and whether the loan was repaid. Here is a tree learned from them.

![A decision tree for loans and its regions](/images/machine-learning-basics/18h-loan-tree.png)

Take someone who earns \$60,000 and spends 45% of it on debt. Their income is under \$76,200, so we go left. It's over \$41,200, so we go right and look at the debt, which is above 35.1%. That puts them in a group where 38 of 44 people defaulted. The tree predicts a default, and it can also report 38/44, or about 86%, as a probability.

Every box in the tree is a **node**, and the one at the top, where everybody starts, is called the **root**. You end up in a **leaf**, which is a box with no more questions. For classification, a leaf predicts the most common label among its training examples. In regression it predicts their average.

The right panel of the figure shows the same tree as a map of income and debt. Every question cuts the map along a straight line parallel to one axis, so the leaves are rectangles. Debt only comes up for people in the middle income range. To get that from a linear model, somebody would have had to think of the combination first.

The tree never adds dollars to percentages. It only asks which side of a cutoff a value falls on. For example, measuring income in cents, or taking its logarithm, moves the cutoff and leaves the same training examples on each side. That's why trees don't need [feature scaling](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling).

Categories can work too, with questions such as "is this person self-employed?" Some libraries, including scikit-learn, want them turned into numbers first, often with [one-hot encoding](/tutorials/machine-learning-basics/linear-regression/#categorical-features).

Rectangles are a poor fit for some patterns. For example, if the true boundary runs diagonally, the tree has to imitate it with a staircase, which takes a lot of questions. Trees also can't follow a trend past the data they've seen. For instance, if you ask a house price tree about a mansion twice as large as any house in its table, it gives the average of whichever leaf the mansion lands in.

## Split criteria

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#split-criteria" data-from="mistakes can miss real progress" data-to="scores the two questions 0.375 and 0.333.">Why do trees split on Gini impurity or entropy instead of accuracy?</p>
</aside>

A tree could ask thousands of different questions first, so we need a way to rank them. A good question sorts the examples into groups that are less mixed than before. We measure how mixed a group is with a number called its **impurity**.

The usual choice for classification is **Gini impurity**. If $p_c$ is the share of class $c$ in a group, then

$$
\text{Gini} = 1 - \sum_c p_c^2.
$$

Suppose you draw two examples from the group at random, putting the first one back before the second draw. The chance that both have label $c$ is $p_c^2$, so taking all of those away from 1 leaves the chance that their labels differ. That's the Gini impurity. It's 0 when everybody in the group has the same label. With two classes it is largest at 0.5, when the group is split evenly.

To score a question, compute the impurity of the two groups it creates and take their average, weighted by how many examples each one holds. If the question sends $n_L$ of the $n$ examples left and $n_R$ right,

$$
\text{score} = \frac{n_L}{n} \, \text{Gini}_L + \frac{n_R}{n} \, \text{Gini}_R
$$

The best question has the lowest score. For a number such as income, one cutoff between each pair of neighboring values is enough, because moving the cutoff within that gap doesn't change who goes left or right.

Let's score one cutoff on ten made-up applicants. Five of them repaid and five defaulted.

| Income, \$1,000s | 22 | 28 | 31 | 36 | 44 | 52 | 58 | 67 | 80 | 95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Defaulted | yes | yes | no | yes | yes | no | no | yes | no | no |

We ask whether income is at most \$48,000. That puts five people in each group, with four defaults on one side and one on the other. Both groups have a 4-to-1 split, so each has an impurity of $1 - 0.8^2 - 0.2^2 = 0.32$, down from 0.50 before the question, and every other cutoff does worse.

To find the best question, the tree simply tries every cutoff for a feature and keeps the best one. A full tree repeats this for all the features, and then does the same inside each of the two groups.

**Entropy** is another common measure of impurity. It says how uncertain you'd be about the label of an example drawn from the group. Each label contributes $-\log_2 p_c$, which is larger for rarer labels, weighted by how often that label comes up.

$$
\text{Entropy} = -\sum_c p_c \log_2 p_c
$$

A class with no examples in the group adds zero. Entropy is also 0 for a pure group, and an even split between two classes gives 1. The **information gain** of a question is the drop from the entropy before the split to the weighted average of the entropies after it. In our example entropy falls from 1 to 0.72, a gain of 0.28. The two measures usually pick similar questions.

You might wonder why we don't just count mistakes. The trouble is that mistakes can miss real progress. Say 40 people repaid and 40 defaulted. One question makes groups of 30/10 and 10/30. Another makes 20/40 and 20/0. Both leave 20 people misclassified. The second question is still better, because everyone in its group of 20 repaid and the tree has nothing left to sort out there. Gini sees the difference and scores the two questions 0.375 and 0.333. In the first question, both groups have an impurity of 0.375. In the second, the mixed group of 60 has 0.444 and the pure group of 20 has 0, which averages to 0.333.

Regression has no classes to mix, so a tree looks at how spread out the labels are. It picks the question with the largest **variance reduction**, the drop from the variance before the split to the weighted average of the variances after it. For example, rents of \$1,500, \$1,600, \$2,000 and \$2,200 have a variance of 81,875. Separate the two cheap ones from the two expensive ones and the weighted average drops to 6,250. Since each leaf predicts a mean, this is the same as minimizing [squared error](/tutorials/machine-learning-basics/learning-from-data/#loss-functions).

This way of building a tree is **greedy**, which means it takes the best question available now and never goes back. A worse first question might have led to a better tree, but there are far too many possible trees to check them all.

## Tree depth and pruning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#tree-depth-and-pruning" data-from="The thin strips are there to catch" data-to="fewer than, say, 20 examples.">Why do deep decision trees overfit, and how do you prevent it?</p>
</aside>

A tree can keep asking questions until every leaf is pure. By then it's often describing individual people, and the next applicant won't share their quirks.

The **depth** of a tree is the largest number of questions anyone has to answer. We let the loan tree grow until it got every training example right, which took a depth of 10 and 55 leaves. The left panel below shows its regions, and the right panel shows the error of trees grown to different depths.

![Overfitting in a deep tree](/images/machine-learning-basics/18h-tree-depth.png)

The thin strips are there to catch one or two people each. They bring the training error to zero, and they're also why the test error climbs from 14% at depth 3 to 21% for the full tree. When we made the data, we gave even the safest applicants a 10% chance of defaulting. Nobody can predict those cases from income and debt, and the deep tree memorizes them.

Deep trees are also unstable. We grew another full tree on 300 different loans from the same source, and the two disagreed on 20% of new applicants. With depth 3, they disagreed on fewer than 6%. This is the high [variance](/tutorials/machine-learning-basics/generalization/#bias-and-variance) problem from chapter 4. A tree suffers from it more than most models do, because one change near the root sends people down different branches and alters every question below.

You can hold a tree back by limiting its depth or by refusing to make leaves with fewer than, say, 20 examples. The risk is stopping too soon, since a question that barely helps on its own sometimes sets up a very good one underneath.

**Pruning** avoids that by growing the big tree first and then cutting the branches that don't help enough. A common version, cost-complexity pruning, compares the trees you can get by cutting branches and keeps the one with the smallest value of

$$
\text{impurity of the leaves} + \alpha \times \text{number of leaves}
$$

where the first term is averaged over the training examples. It works like the penalties in [ridge](/tutorials/machine-learning-basics/generalization/#ridge-regression) and lasso. A larger $\alpha$ makes each leaf more expensive, so more branches go. We picked $\alpha$ for the loan tree with [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation), and only 4 of the 55 leaves were left. That's [the tree we started with](#decision-trees). Its test error is 13.5%. The best possible rule for this data would still get 11.8% wrong.

## Bagging

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#bagging" data-from="More trees shrink the second part" data-to="the average misses in that direction too.">Why does averaging many trees reduce variance but not bias?</p>
</aside>

Deep trees are wrong in an erratic way. Each one picks up real patterns along with accidents of its own training set, and the accidents vary from tree to tree. If we average many of them, the accidents partly cancel while the shared patterns stay.

We only have one training set, though. The [bootstrap](/tutorials/machine-learning-basics/evaluation-in-practice/#bootstrap-confidence-intervals) gets around that by drawing rows from it with replacement until we have a new table of the same size. Each new table repeats some rows and leaves others out, which is enough to make an unstable deep tree come out differently. Grow one on each resampled table, then average the predictions. With $B$ trees, where tree $b$ predicts $\hat{f}_b(x)$, the result is

$$
\hat{y} = \frac{1}{B} \sum_{b=1}^{B} \hat{f}_b(x)
$$

For classification, average the probabilities or let the trees vote. The whole method is called **bagging**, short for bootstrap aggregating. Its result is an **ensemble**, a group of models that make predictions together.

How much does averaging help? Suppose each tree's prediction has variance $\sigma^2$, and any two trees have [correlation](/tutorials/machine-learning-basics/probability-and-statistics/#independence) $\rho$, which says how strongly their predictions move together. A correlation of 1 means they always go wrong in the same way, and at 0 there is no such tendency. The share $\rho \sigma^2$ of the variance is common to all the trees, so averaging can't cancel it. The rest, $(1 - \rho) \sigma^2$, is particular to each tree, and averaging $B$ trees divides it by $B$. Together, the average has variance

$$
\rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2.
$$

More trees shrink the second part and do nothing to the first. For example, with $\sigma^2 = 1$ and $\rho = 0.5$, ten trees bring the variance down to 0.55. A hundred get it to 0.505, and it never goes below 0.5. If the trees are all fooled by the same few rows, adding more of them won't outvote the mistake.

Averaging doesn't reduce bias either. If every tree misses in the same direction, the average misses in that direction too. That's why bagging uses deep trees, which have low bias and plenty of variance to remove. You do lose the ability to read the model, since nobody can go through hundreds of trees.

## Random forests

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#random-forests" data-from="If one feature is clearly the strongest" data-to="has to find another way in.">Why does a random forest hide some features at each split?</p>
</aside>

Bagging stalls when its trees look alike, and they often do. If one feature is clearly the strongest, nearly every resampled table puts it at the root, and the trees go on to make similar mistakes.

A **random forest** adds a simple change. At each split, the tree may only choose from a few randomly picked features. Sometimes the strongest feature isn't among them, and the tree has to find another way in. A common setting for classification is the square root of the number of features.

We tried both methods on the 1,797 [handwritten digits](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 5. Each image has 64 features, one brightness value per pixel, so the forest looks at 8 per question. We trained on 1,257 images and tested on the other 540, then averaged over five runs.

| 300 trees | Average error of one tree | Correlation of mistakes | Error of the ensemble |
| --- | --- | --- | --- |
| Bagging, all 64 features | 17.5% | 0.31 | 3.9% |
| Random forest, 8 per split | 24.3% | 0.20 | 2.4% |

![Test error on handwritten digits](/images/machine-learning-basics/18h-forest-error.png)

A single tree grown on all the training rows gets about 15% of the test images wrong. That's a bit better than the 17.5% for trees grown on resampled rows, and far behind either ensemble.

Taken one at a time, the forest's trees are clearly worse. They disagree more about which images to get wrong, though, so averaging cancels more of their mistakes and the forest ends up ahead. Hiding features doesn't always help. If only a handful of your features carry any signal, a small random pick will often contain none of them, and letting the trees see more features works better.

The curves flatten out after 100 trees or so. Extra trees don't make a forest overfit more, because every tree is grown independently in the same way and adding one only makes the average steadier. They do cost time, so you pick a number large enough for the error to settle.

The bootstrap also lets us estimate the error on new data without setting any rows aside. One draw misses a given row with probability $1 - 1/n$, so all $n$ draws miss it with probability $(1 - 1/n)^n$, which is about 37% for a large table. Each tree therefore never sees about 37% of the rows, and we can predict each row using only the trees that never saw it. The error we get is called the **out-of-bag error**. For the digits forest it was 2.5%, close to the 2.4% on the test set. It has the same limits as an ordinary random split. For example, if one patient has several rows, or the job is to predict the future, you still need the [grouped or time-ordered splits](/tutorials/machine-learning-basics/generalization/#cross-validation) from chapter 4.

## Gradient boosting

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#gradient-boosting" data-from="Forests grow their trees independently" data-to="fitted to what remains.">What is the difference between a random forest and gradient boosting?</p>
</aside>

Forests grow their trees independently, so no tree knows what the others got wrong. We could also build them in order and have each new tree work on the mistakes that remain.

**Gradient boosting** does this. It starts with a simple guess, usually the mean label. Then it looks at the residuals, $y - \hat{y}$, and fits a small tree to them. Adding that tree to the model shrinks the residuals, and the next tree is fitted to what remains.

Each step usually adds only part of the new tree. If $F_m(x)$ is the prediction after $m$ trees and $h_m(x)$ is the output of tree number $m$, then

$$
F_m(x) = F_{m-1}(x) + \eta \, h_m(x)
$$

where the learning rate $\eta$ is a number such as 0.1. This is called **shrinkage**. It leaves some of the error for later trees, so no single tree has too much influence.

Here are two rounds on four made-up houses. Each tree asks a single question, which is called a **stump**, and the learning rate is 0.5. scikit-learn's `GradientBoostingRegressor` gives the same four predictions.

```python
import numpy as np

def fit_stump(x, r):
    values, best = np.unique(x), None
    for cut in (values[:-1] + values[1:]) / 2:
        left, right = r[x <= cut].mean(), r[x > cut].mean()
        error = ((r - np.where(x <= cut, left, right)) ** 2).sum()
        if best is None or error < best[0]:
            best = (error, cut, left, right)
    return best[1:]

def boost(x, y, rounds, lr):
    prediction = np.full(len(y), y.mean())
    for _ in range(rounds):
        cut, left, right = fit_stump(x, y - prediction)
        prediction += lr * np.where(x <= cut, left, right)
    return prediction

size = np.array([900, 1100, 1500, 2400])
price = np.array([200.0, 220.0, 300.0, 480.0])      # thousands of dollars

print(boost(size, price, rounds=2, lr=0.5))         # [240. 240. 300. 420.]
```

The typical miss, measured as [RMSE](/tutorials/machine-learning-basics/linear-regression/#root-mean-squared-error), starts at about \$110,000. It falls to \$64,000 after the first tree and \$37,000 after the second.

The code returns predictions for the training houses only. To price a new one you'd store the stumps and add them up.

Stumps are crude, but their sum can take almost any shape in one feature. We made up 120 car trips through a city, with a morning and an evening rush hour, and boosted stumps with a learning rate of 0.3.

![Boosted predictions after 1, 10 and 100 trees](/images/machine-learning-basics/18h-boosting-rounds.png)

The first stump finds only the quiet hours before dawn. By 100 trees both rush hours are there, and nobody had to tell the model to expect two peaks.

The word "gradient" comes from [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent). Take half the squared error, $L = \frac{1}{2}(y - \hat{y})^2$. Its slope with respect to the prediction is $-(y - \hat{y})$. Going downhill means moving the prediction by the residual, and that's what each tree learns to do.

With that view we can swap in another loss. For yes-or-no labels the trees add up to a score $z$, and the sigmoid turns it into a probability $p$. The downhill direction for [cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy) is $y - p$, so each new tree is fitted to that.

## Boosting controls

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#boosting-controls" data-from="Each boosted tree chases" data-to="if you keep adding trees.">Why can gradient boosting overfit when you add more trees?</p>
</aside>

Each boosted tree chases whatever error is left, and after a while what's left is mostly noise. Unlike a forest, a boosted model can overfit if you keep adding trees.

The learning rate and the number of trees have to be chosen together, since smaller steps need more of them. We tried three learning rates on 500 made-up house sales, with trees of depth 3, and checked each one on 500 other sales. Errors are RMSE in thousands of dollars.

| Learning rate | Best number of trees | Validation error there | Validation error at 2,000 trees |
| --- | --- | --- | --- |
| 1.0 | 8 | 40.3 | 47.2 |
| 0.1 | 47 | 32.9 | 37.5 |
| 0.01 | 526 | 33.0 | 34.5 |

The prices include random noise with a standard deviation of 30, so 33 is close to as good as it gets. Full-size steps do badly even at their best. Going from 0.1 to 0.01 gains nothing here and takes eleven times as many trees. People often fix a rate around 0.05 or 0.1 and then choose the number of trees with a validation set.

[Early stopping](/tutorials/machine-learning-basics/generalization/#hyperparameter-search) does this in a single training run. Watch the error on a validation set while trees are being added, and stop once it hasn't improved for a while, say 50 trees.

Tree depth controls how many features can work together. A stump looks at one feature, so a sum of stumps can't let one feature change the effect of another. For example, it can't make the effect of debt depend on income. Depths of 3 to 8 are common. That's shallow next to the trees in a forest, because here it's the sequence that brings down the bias. Training each tree on a random part of the rows or columns often helps too, because the trees then don't all fit the same noise.

If you want something decent with little tuning, a random forest is the safer start. Boosting often ends up more accurate on tables, but it's easier to get wrong.

Here are the three ways of combining trees side by side.

| | Bagging | Random forest | Gradient boosting |
| --- | --- | --- | --- |
| How trees are built | Independently | Independently | One after another |
| What each tree sees | Resampled rows | Resampled rows, and a few random features at each split | The errors that are left |
| Typical trees | Deep | Deep | Shallow |
| What it mainly reduces | Variance | Variance | Bias |
| Adding too many trees | Only costs time | Only costs time | Can overfit |

<details class="cm-collapse" id="xgboost-lightgbm-and-catboost">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">XGBoost, LightGBM and CatBoost</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Most gradient boosting in practice uses one of three libraries. All of them can group feature values into bins, which leaves fewer cutoffs to try.

**XGBoost** adds a penalty on large leaf values, much like ridge does for weights, and takes it into account when choosing splits too. It uses the slope of the loss and also its curvature, which says how quickly the slope changes. For half the squared error, the value of a leaf becomes

$$
\frac{\text{sum of the residuals in the leaf}}{\text{number of examples in the leaf} + \lambda}.
$$

Here $\lambda$ is the strength of the penalty. For example, with $\lambda = 1$, a leaf holding one house with a residual of 180 would output 90 instead of 180. XGBoost also handles missing values by learning which way to send them at each split.

**LightGBM** was designed for speed on large tables. Many tree builders grow a whole level at a time, while LightGBM always splits the leaf that lowers the loss most. This often reaches a low error with fewer leaves, but on a small table it can overfit.

**CatBoost** concentrates on categories. For example, a city column with thousands of values makes one-hot encoding awkward, and a tempting shortcut is to replace each city with its average label. That lets a row's own label slip into its features, which is a form of [data leakage](/tutorials/machine-learning-basics/generalization/#data-leakage). CatBoost puts the rows in a random order and computes each row's average from the rows before it.

</details>

## Feature importance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#feature-importance" data-from="Impurity importance adds up" data-to="so it also gets credit.">Why can impurity-based feature importance be misleading?</p>
</aside>

People will want to know which features an ensemble relies on, and you can't answer by reading hundreds of trees. An importance score sums it up with one number per feature.

**Impurity importance** adds up how much each feature lowered the impurity, over all the questions that used it. It costs nothing extra, because those numbers were computed during training. The drawback is that a question that only memorized noise lowered the training impurity too, so it also gets credit.

**Permutation importance** uses data the model wasn't trained on. Shuffle one column so that its values land in the wrong rows, and see how much worse the predictions get. If the model depended on that column, accuracy drops.

To compare the two, we gave the loan data a third column with a random application number and trained a forest of 500 trees.

![Two importance scores for the same forest](/images/machine-learning-basics/18h-feature-importance.png)

Impurity importance gives the application number 19% of the credit. Every row has a different number, so there are plenty of places to cut, and deep trees can usually find one that happens to separate a few people. With only three columns, the square-root setting also lets this forest look at just one random feature per question, so it sometimes has no choice but to use the application number. Shuffling that column on 2,000 new loans does nothing to the accuracy.

Permutation importance can mislead you too, when two columns say nearly the same thing. We added monthly pay, which is almost exactly yearly income divided by 12. Before that, shuffling income cost the forest 26.5 points of accuracy. Now it costs 9.0, because the forest can still read the other column. Shuffle both together and the loss is 27.4. It helps to look for strongly correlated features first and shuffle them as a group.

Neither score says what would happen if you changed something in the world. For example, a high score for income means this model uses income to predict. Whether a raise would make somebody repay their loan is a question about causes, and, as with [regression coefficients](/tutorials/machine-learning-basics/linear-regression/#coefficient-interpretation), the model alone can't settle it.

## Key takeaways

- A decision tree predicts by asking questions about one feature at a time. It handles cutoffs and interactions without scaling, but it's clumsy with diagonal boundaries and can't extend a trend beyond its training data.
- Each question is chosen to leave the groups less mixed, as measured by Gini impurity or entropy. Regression trees reduce variance instead.
- A fully grown tree memorizes its training set and can change a lot when the data changes. You can reduce both problems by limiting depth and leaf size or by pruning.
- Bagging averages deep trees grown on bootstrap samples. The correlation between the trees limits how far the variance can fall, and random forests lower it by hiding some features at every split.
- In gradient boosting, small trees are added one after another to fix the remaining errors. Too many of them will overfit, so use a validation set to decide when to stop.
- Be careful with importance scores. Noise columns often get credit for the impurity they lowered in training. Shuffling on new data fixes that, but a column with a near copy will look less important than it is. Neither score tells you about causes.
