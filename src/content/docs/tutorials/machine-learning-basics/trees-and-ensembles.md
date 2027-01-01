---
title: "Trees and Ensembles"
description: "How decision trees choose their questions, why deep trees overfit, and how bagging, random forests and gradient boosting combine many trees into one model."
sidebar:
  order: 8
  label: "Trees and Ensembles"
lastUpdated: 2026-12-31
---

The tables that businesses and hospitals keep are messy. Amounts sit next to categories, one column often matters only because of what another one says, and an effect can switch on all at once when a value passes some limit. A weighted sum has trouble with all of this. It gives every feature a single weight, and that weight applies everywhere.

You can help a linear model along by adding squares, interactions and one-hot columns by hand, but then you have to guess which ones are needed. A decision tree finds cutoffs and combinations by itself, by asking the data a sequence of simple questions.

A single tree is easy to read and not very accurate. Most of this chapter is about fixing the accuracy by combining many trees. On ordinary tables, those combinations are still among the hardest models to beat.

## Decision trees

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#decision-trees" data-from="The tree never adds dollars to percentages." data-to="leaves the same training examples on each side.">Why doesn't a decision tree need feature scaling?</p>
</aside>

Some decisions depend on a few conditions, checked in a sensible order. A **decision tree** stores a prediction rule in that form. It starts with one yes-or-no question about one feature, and the answer decides which question comes next. When the questions run out, you have a prediction.

Loans suit this well. We made up 300 past loans with the applicant's income, the share of that income already going to debt payments, and whether the loan was repaid. Here is a tree learned from them.

![A decision tree for loans and its regions](/images/machine-learning-basics/18h-loan-tree.png)

Take someone who earns \$60,000 and spends 45% of it on debt. Their income is under \$76,200, so we go left. It's over \$41,200, so we go right and look at the debt, which is above 35.1%. That puts them in a group where 38 of 44 people defaulted. The tree predicts a default, and it can also report 38/44, or about 86%, as a probability.

Every box in the tree is a **node**, and the one at the top, where everybody starts, is called the **root**. You end up in a **leaf**, which is a box with no more questions. For classification, a leaf predicts the most common label among its training examples. In regression it predicts their average.

Every question cuts the plane along a straight line parallel to one axis, so the leaves are rectangles. Debt only comes up for people in the middle income range. To get that from a linear model, somebody would have had to think of the combination first.

The tree never adds dollars to percentages. It only asks which side of a cutoff a value falls on. Measuring income in cents, or taking its logarithm, moves the cutoff and leaves the same training examples on each side. That's why trees don't need [feature scaling](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling).

Categories can work too, with questions such as "is this person self-employed?" Some libraries, including scikit-learn, want them turned into numbers first, often with [one-hot encoding](/tutorials/machine-learning-basics/linear-regression/#categorical-features).

Rectangles are a poor fit for some patterns. If the true boundary runs diagonally, the tree has to imitate it with a staircase, which takes a lot of questions. Trees also can't follow a trend past the data they've seen. Ask a house price tree about a mansion twice as large as any house in its table, and it gives the average of whichever leaf the mansion lands in.

## Split criteria

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#split-criteria" data-from="mistakes can miss real progress" data-to="scores the two questions 0.375 and 0.333.">Why don't trees simply choose the question that leaves the fewest mistakes?</p>
</aside>

A tree could ask thousands of different questions first, so we need a way to rank them. A good question sorts the examples into groups that are less mixed than before. What we need is a number for how mixed a group is, called its **impurity**.

The usual choice for classification is **Gini impurity**. If $p_c$ is the share of class $c$ in a group, then

$$
\text{Gini} = 1 - \sum_c p_c^2.
$$

Suppose you draw two examples from the group at random, putting the first one back before the second draw. Gini is the chance that their labels differ. It's 0 when everybody in the group has the same label. With two classes it is largest at 0.5, when the group is split evenly.

To score a question, compute the impurity of the two groups it creates and take their average, weighted by how many examples each one holds. The best question has the lowest score. For a number such as income, one cutoff between each pair of neighboring values is enough.

### Practice: One Gini split

Let's score one cutoff on ten made-up applicants. Five of them repaid and five defaulted.

| Income, \$1,000s | 22 | 28 | 31 | 36 | 44 | 52 | 58 | 67 | 80 | 95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Defaulted | yes | yes | no | yes | yes | no | no | yes | no | no |

<details class="cm-steps not-content" data-walkthrough="one-gini-split">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Impurity before and after one question</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How a split turns one mixed group into two cleaner ones.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>Before any question, half the group repaid and half defaulted. The Gini impurity is 1 − (0.5² + 0.5²) = 0.50.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>We ask whether income is at most $48,000, halfway between 44 and 52. Five people say yes, and 4 of them defaulted. The other five include 1 default.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The first group has impurity 1 − (0.8² + 0.2²) = 0.32. The second has the same shares the other way around, so it also gets 0.32.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Each group holds half the people, so the weighted average is 0.5 × 0.32 + 0.5 × 0.32 = 0.32. The question lowers the impurity from 0.50 to 0.32.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>Every other cutoff does worse. The closest are $29,500 and $73,500, which both score 0.375.</div></li>
</ol>
</details>

To find the best question, the tree simply tries every cutoff for a feature and keeps the best one. A full tree repeats this for all the features, and then does the same inside each of the two groups.

Entropy is another common measure of impurity.

$$
\text{Entropy} = -\sum_c p_c \log_2 p_c
$$

A class with no examples in the group adds zero. Entropy is also 0 for a pure group, and an even split between two classes gives 1. In our example it falls from 1 to 0.72, and that drop of 0.28 is called the **information gain**. The two measures usually pick similar questions.

You might wonder why we don't just count mistakes. The trouble is that mistakes can miss real progress. Say 40 people repaid and 40 defaulted. One question makes groups of 30/10 and 10/30. Another makes 20/40 and 20/0. Both leave 20 people misclassified. The second question is still better, because everyone in its group of 20 repaid and the tree has nothing left to sort out there. Gini sees the difference and scores the two questions 0.375 and 0.333.

Regression has no classes to mix, so a tree looks at how spread out the labels are. It picks the question that lowers their variance the most, which is called **variance reduction**. For example, rents of \$1,500, \$1,600, \$2,000 and \$2,200 have a variance of 81,875. Separate the two cheap ones from the two expensive ones and the weighted average drops to 6,250. Since each leaf predicts a mean, this is the same as minimizing [squared error](/tutorials/machine-learning-basics/learning-from-data/#loss-functions).

All of this is greedy. The tree takes the best question available now and never goes back, even if a worse first question would have led to a better tree.

## Tree depth and pruning

A tree can keep asking questions until every leaf is pure. By then it's often describing individual people, and the next applicant won't share their quirks.

The **depth** of a tree is the largest number of questions anyone has to answer. We let the loan tree grow until it got every training example right, which took a depth of 10 and 55 leaves.

![Overfitting in a deep tree](/images/machine-learning-basics/18h-tree-depth.png)

The thin strips are there to catch one or two people each. They bring the training error to zero, and they're also why the test error climbs from 14% at depth 3 to 21% for the full tree. When we made the data, we gave even the safest applicants a 10% chance of defaulting. Nobody can predict those cases from income and debt, and the deep tree memorizes them.

Deep trees are also unstable. We grew another full tree on 300 different loans from the same source, and the two disagreed on 20% of new applicants. With depth 3, they disagreed on fewer than 6%. This is the high [variance](/tutorials/machine-learning-basics/generalization/#bias-and-variance) problem from chapter 3. A tree suffers from it more than most models do, because one change near the root sends people down different branches and alters every question below.

You can hold a tree back by limiting its depth or by refusing to make leaves with fewer than, say, 20 examples. The risk is stopping too soon, since a question that barely helps on its own sometimes sets up a very good one underneath.

**Pruning** avoids that by growing the big tree first and then cutting branches that don't earn their keep. A common version, cost-complexity pruning, looks for the smallest value of

$$
\text{impurity of the leaves} + \alpha \times \text{number of leaves}
$$

where the first term is averaged over the training examples. It works like the penalties in [ridge](/tutorials/machine-learning-basics/generalization/#ridge-regression) and lasso. A larger $\alpha$ makes each leaf more expensive, so more branches go. We picked $\alpha$ for the loan tree with [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation), and only 4 of the 55 leaves were left. That's the tree you saw at the start of the chapter. Its test error is 13.5%. The best possible rule for this data would still get 11.8% wrong.

## Bagging

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#bagging" data-from="More trees shrink the second part" data-to="it never goes below 0.5.">Why can't adding more trees to a bagged ensemble remove all of its variance?</p>
</aside>

Deep trees are wrong in an erratic way. Each one picks up real patterns along with accidents of its own training set, and the accidents vary from tree to tree. If we average many of them, the accidents partly cancel while the shared patterns stay.

We only have one training set, though. The [bootstrap](/tutorials/machine-learning-basics/classification-metrics/#bootstrap-confidence-intervals) gets around that by drawing rows from it with replacement until we have a new table of the same size. Grow a deep tree on each resampled table, then average the predictions. For classification, average the probabilities or let the trees vote. This is **bagging**, short for bootstrap aggregating, and a group of models that predict together is called an **ensemble**.

How much does averaging help? Suppose each tree's prediction has variance $\sigma^2$, and any two trees have correlation $\rho$, which says how strongly their predictions move together. A correlation of 1 means they always go wrong in the same way, and 0 means their errors have nothing to do with each other. The average of $B$ trees has variance

$$
\rho \sigma^2 + \frac{1 - \rho}{B} \sigma^2.
$$

More trees shrink the second part and do nothing to the first. With $\sigma^2 = 1$ and $\rho = 0.5$, ten trees bring the variance down to 0.55. A hundred get it to 0.505, and it never goes below 0.5. If the trees are all fooled by the same few rows, adding more of them won't outvote the mistake.

Averaging doesn't reduce bias either. If every tree misses something in the same direction, so does the average. That's why bagging uses deep trees, which have low bias and plenty of variance to remove. You do lose the ability to read the model, since nobody can go through hundreds of trees.

## Random forests

Bagging stalls when its trees look alike, and they often do. If one feature is clearly the strongest, nearly every resampled table puts it at the root, and the trees go on to make similar mistakes.

A **random forest** adds a simple change. At each split, the tree may only choose from a few randomly picked features. Sometimes the strongest feature isn't among them, and the tree has to find another way in. A common setting for classification is the square root of the number of features.

We tried both methods on the 1,797 [handwritten digits](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 4. Each image has 64 features, one brightness value per pixel, so the forest looks at 8 per question. We trained on 1,257 images and tested on the other 540, then averaged over five runs.

| 300 trees | Average error of one tree | Correlation of mistakes | Error of the ensemble |
| --- | --- | --- | --- |
| Bagging, all 64 features | 17.5% | 0.31 | 3.9% |
| Random forest, 8 per split | 24.3% | 0.20 | 2.4% |

![Test error on handwritten digits](/images/machine-learning-basics/18h-forest-error.png)

A single tree grown on all the training rows gets about 15% of the test images wrong. That's a bit better than the 17.5% for trees grown on resampled rows, and far behind either ensemble.

Taken one at a time, the forest's trees are clearly worse. They disagree more about which images to get wrong, though, and that wins out in the average. It doesn't always. If only a handful of your features carry any signal, a small random pick will often contain none of them, and letting the trees see more features works better.

The curves flatten out after 100 trees or so. Extra trees don't make a forest overfit more. They do cost time, so you pick a number large enough for the error to settle.

The bootstrap also gives us a nearly free test. Each tree misses about 37% of the rows, because that's the chance a row never gets drawn. So we can predict each row using only the trees that never saw it. The error we get is called the **out-of-bag error**. For the digits forest it was 2.5%, close to the 2.4% on the test set. It has the same blind spots as an ordinary random split. If one patient has several rows, or the job is to predict the future, you still need the grouped or time-ordered splits from chapter 3.

## Gradient boosting

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/trees-and-ensembles/#gradient-boosting" data-from="Its slope with respect to the prediction" data-to="what each tree learns to do.">What does fitting residuals have to do with gradients?</p>
</aside>

Forests grow their trees independently, so no tree knows what the others got wrong. We could also build them in order and have each new tree work on the mistakes that remain.

**Gradient boosting** does this. It starts with a simple guess, usually the mean label. Then it looks at the residuals, $y - \hat{y}$, and fits a small tree to them. Adding that tree to the model shrinks the residuals, and the next tree is fitted to what remains.

Each step usually adds only part of the new tree. If $F_m(x)$ is the prediction after $m$ trees and $h_m(x)$ is the output of tree number $m$, then

$$
F_m(x) = F_{m-1}(x) + \eta \, h_m(x)
$$

where the learning rate $\eta$ is a number such as 0.1. This is called **shrinkage**. It leaves some of the error for later trees, so no single tree has too much say.

### Practice: Two boosting rounds

Four made-up houses have 900, 1,100, 1,500 and 2,400 square feet. They sold for \$200,000, \$220,000, \$300,000 and \$480,000. Each tree here asks a single question, which is called a **stump**. We use a learning rate of 0.5 so that the numbers stay round.

<details class="cm-steps not-content" data-walkthrough="two-boosting-rounds">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Two stumps on four house prices</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How each tree fixes part of the error left by the ones before. Prices are in thousands of dollars.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The first guess is the mean price, (200 + 220 + 300 + 480) / 4 = 300. The residuals are −100, −80, 0 and 180.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The stump with the lowest squared error cuts at 1,950 square feet. It outputs −60 for the three smaller houses, which is their mean residual, and 180 for the largest.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>We add half of that. The three smaller houses move to 300 − 30 = 270, and the largest moves to 300 + 90 = 390.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The new residuals are −70, −50, 30 and 90. This time the best cut is at 1,300 square feet, with −60 on the left and 60 on the right.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>Adding half again gives 240, 240, 300 and 420. The residuals are now −40, −20, 0 and 60.</div></li>
</ol>
</details>

The typical miss, measured as [RMSE](/tutorials/machine-learning-basics/linear-regression/#regression-metrics), starts at about \$110,000. It falls to \$64,000 after the first tree and \$37,000 after the second. The second stump chose a different cutoff because the first had already dealt with much of the error on the largest house.

Here is the same calculation in code. scikit-learn's `GradientBoostingRegressor` gives the same four predictions.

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

This returns predictions for the training houses only. To price a new one you'd store the stumps and add them up.

Stumps are crude, but their sum can take almost any shape in one feature. We made up 120 car trips through a city, with a morning and an evening rush hour, and boosted stumps with a learning rate of 0.3.

![Boosted predictions after 1, 10 and 100 trees](/images/machine-learning-basics/18h-boosting-rounds.png)

The first stump finds only the quiet hours before dawn. By 100 trees both rush hours are there, and nobody had to tell the model to expect two peaks.

The word "gradient" comes from [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent). Take half the squared error, $L = \frac{1}{2}(y - \hat{y})^2$. Its slope with respect to the prediction is $-(y - \hat{y})$. Going downhill means moving the prediction by the residual, and that's what each tree learns to do.

With that view we can swap in another loss. For yes-or-no labels the trees add up to a score $z$, and the sigmoid turns it into a probability $p$. The downhill direction for [cross entropy](/tutorials/machine-learning-basics/logistic-regression/#cross-entropy) is $y - p$, so each new tree is fitted to that.

## Boosting controls

Each boosted tree chases whatever error is left, and after a while what's left is mostly noise. Unlike a forest, a boosted model can overfit if you keep adding trees.

The learning rate and the number of trees have to be chosen together, since smaller steps need more of them. We tried three learning rates on 500 made-up house sales, with trees of depth 3, and checked each one on 500 other sales. Errors are RMSE in thousands of dollars.

| Learning rate | Best number of trees | Validation error there | Validation error at 2,000 trees |
| --- | --- | --- | --- |
| 1.0 | 8 | 40.3 | 47.2 |
| 0.1 | 47 | 32.9 | 37.5 |
| 0.01 | 526 | 33.0 | 34.5 |

The prices include random noise with a standard deviation of 30, so 33 is close to as good as it gets. Full-size steps do badly even at their best. Going from 0.1 to 0.01 gains nothing here and takes eleven times as many trees. People often fix a rate around 0.05 or 0.1 and let the data pick the number of trees.

[Early stopping](/tutorials/machine-learning-basics/generalization/#hyperparameter-search) is how the data picks. Watch the error on a validation set while trees are being added, and stop once it hasn't improved for a while, say 50 trees.

Tree depth controls how many features can work together. A stump looks at one feature, so a sum of stumps can't make the effect of debt depend on income. Depths of 3 to 8 are common. That's shallow next to the trees in a forest, because here it's the sequence that brings down the bias. Training each tree on a random part of the rows or columns often helps too.

If you want something decent with little tuning, a random forest is the safer start. Boosting often ends up more accurate on tables, but it's easier to get wrong.

<details class="cm-collapse" id="xgboost-lightgbm-and-catboost">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">XGBoost, LightGBM and CatBoost</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Most gradient boosting in practice uses one of three libraries. All of them can group feature values into bins, which leaves fewer cutoffs to try.

**XGBoost** adds a penalty on large leaf values, much like ridge does for weights, and takes it into account when choosing splits too. It uses the slope of the loss and also its curvature, which says how quickly the slope changes. For half the squared error, the value of a leaf becomes

$$
\frac{\text{sum of the residuals in the leaf}}{\text{number of examples in the leaf} + \lambda}.
$$

Here $\lambda$ is the strength of the penalty. With $\lambda = 1$, a leaf holding one house with a residual of 180 would output 90 instead of 180. XGBoost also handles missing values by learning which way to send them at each split.

**LightGBM** was designed for speed on large tables. Many tree builders grow a whole level at a time, while LightGBM always splits the leaf that lowers the loss most. This often reaches a low error with fewer leaves, but on a small table it can overfit.

**CatBoost** concentrates on categories. A city column with thousands of values makes one-hot encoding awkward, and a tempting shortcut is to replace each city with its average label. That lets a row's own label slip into its features, which is a form of [data leakage](/tutorials/machine-learning-basics/generalization/#data-leakage). CatBoost puts the rows in a random order and computes each row's average from the rows before it.

</details>

## Feature importance

People will want to know which features an ensemble relies on, and you can't answer by reading hundreds of trees. An importance score sums it up with one number per feature.

**Impurity importance** adds up how much each feature lowered the impurity, over all the questions that used it. It costs nothing extra, because those numbers were computed during training. That's also its weakness. A question that only memorized noise lowered the training impurity too, and it gets credit for that.

**Permutation importance** uses data the model wasn't trained on. Shuffle one column so that its values land in the wrong rows, and see how much worse the predictions get. If the model depended on that column, accuracy drops.

To compare the two, we gave the loan data a third column with a random application number and trained a forest of 500 trees.

![Two importance scores for the same forest](/images/machine-learning-basics/18h-feature-importance.png)

Impurity importance gives the application number 19% of the credit. Every row has a different number, so there are plenty of places to cut, and deep trees can usually find one that happens to separate a few people. With only three columns, the square-root setting also lets this forest look at just one random feature per question, so it sometimes has no choice but to use the application number. Shuffling that column on 2,000 new loans does nothing to the accuracy.

Permutation importance has a trap of its own when two columns say nearly the same thing. We added monthly pay, which is almost exactly yearly income divided by 12. Before that, shuffling income cost the forest 26.5 points of accuracy. Now it costs 9.0, because the forest can still read the other column. Shuffle both together and the loss is 27.4. It helps to look for strongly correlated features first and shuffle them as a group.

Neither score says what would happen if you changed something in the world. A high score for income means this model uses income to predict. Whether a raise would make somebody repay their loan is a question about causes, and, as with [regression coefficients](/tutorials/machine-learning-basics/linear-regression/#coefficient-interpretation), the model alone can't settle it.

## Key takeaways

- A decision tree predicts by asking questions about one feature at a time. It handles cutoffs and interactions without scaling, but it's clumsy with diagonal boundaries and can't extend a trend beyond its training data.
- Each question is chosen to leave the groups less mixed, as measured by Gini impurity or entropy. Regression trees reduce variance instead.
- A fully grown tree memorizes its training set and can change a lot when the data changes. Limits on depth and leaf size help, and so does pruning.
- Bagging averages deep trees grown on bootstrap samples. The correlation between the trees limits how far the variance can fall, and random forests lower it by hiding some features at every split.
- In gradient boosting, small trees are added one after another to fix the remaining errors. Too many of them will overfit, so use a validation set to decide when to stop.
- Be careful with importance scores. Noise columns often get credit for the impurity they lowered in training. Shuffling on new data fixes that, but a column with a near copy will look less important than it is. Neither score tells you about causes.

So far every example has come with an answer to learn from. In the next chapter the labels are gone, and we look for groups in the data without them.
