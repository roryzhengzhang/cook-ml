---
title: "Linear Regression"
description: "How a few weights can stand in for a table of examples: least squares, gradient descent, one-hot and squared features, regression metrics, residual plots, and what coefficients can and can't tell you."
sidebar:
  order: 2
  label: "Linear Regression"
lastUpdated: 2026-12-31
---

A model that keeps every example has two drawbacks. It gets slower as the data grows, because each new question means another search through the table. It also can't tell you much about the pattern it's using. Nearest neighbors has no answer if you ask how much one feature is worth.

Often the labels follow the features in a fairly steady way, and then we don't need the whole table. A few numbers can describe the trend, and a prediction takes a moment of arithmetic.

**Linear regression** is the simplest way to do this. We'll find those numbers in two ways, first with a formula and then by taking small steps downhill. After that come the jobs around the fitting, from preparing columns that aren't plain numbers to deciding how far to trust the result.

## The linear model

To replace a table with a few numbers, we have to assume something about how the features and the label are related. The simplest useful assumption is that each feature pushes the prediction up or down at a steady rate, and that the pushes add up.

Taxi fares really do work this way. Say a city charges \$3 to get in, \$2 for each mile, and 50 cents for each minute stuck in traffic. A 5-mile ride with 8 minutes of traffic costs $3 + 2 \times 5 + 0.5 \times 8 = 17$ dollars.

A **linear model** has the same form, for any number of features $d$:

$$
\hat{y} = b + w_1 x_1 + w_2 x_2 + \dots + w_d x_d
$$

Each feature $x_j$ gets its own **weight** $w_j$, which says how much the prediction changes when that feature goes up by one. The **intercept** $b$ is the prediction when every feature is zero. For the taxi, that's the \$3 you owe before the car moves. This kind of calculation is called a weighted sum, and you'll often see it shortened to $\hat{y} = w \cdot x + b$.

The weights and the intercept are the model's **parameters**, the numbers that get set during training. With a taxi, somebody printed them on the door. Usually nobody knows them. It's as if you only had a pile of old receipts and had to work out the rates.

With one feature, the model is a straight line, and the weight is its slope.

The assumption can be wrong, of course. If the first 300 square feet of an apartment matter far more than the next 300, no single rate per square foot will be right everywhere.

## Least squares

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#least-squares" data-from="If we simply added them up" data-to="Squaring prevents that">Why not pick the line whose residuals add up to zero?</p>
</aside>

Real data almost never falls exactly on a line, so every line we could draw will miss some of the points. We need a way to say which misses are the least bad.

The miss on one example is its **residual**, the true label minus the prediction, $y - \hat{y}$. It's positive when the label is above the line and negative when it's below. If we simply added them up, a miss of +100 and a miss of −100 would cancel, and a terrible line could look perfect. Squaring prevents that, and it gives us the [squared error](/tutorials/machine-learning-basics/learning-from-data/#loss-functions) from chapter 1.

**Least squares** picks the weights and intercept with the smallest total squared error over the training set:

$$
\sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2
$$

Here $n$ is the number of training examples, and $y^{(i)}$ and $\hat{y}^{(i)}$ are the label and the prediction for example $i$. Dividing the sum by $n$ gives the mean squared error, or MSE. The same line wins either way.

With one feature, we can work out the answer using something we already know. Suppose the slope $w$ were fixed. Then the intercept would be one constant added to every prediction, and [the best constant under squared error is a mean](/tutorials/machine-learning-basics/learning-from-data/#baselines). Here it's the mean of $y - wx$, which gives

$$
b = \bar{y} - w\bar{x}
$$

where $\bar{x}$ and $\bar{y}$ are the averages of the feature and the label. So the best line always passes through the average point $(\bar{x}, \bar{y})$. Putting this $b$ back into the total and finding the slope that makes it smallest gives

$$
w = \frac{\sum_i (x^{(i)} - \bar{x})(y^{(i)} - \bar{y})}{\sum_i (x^{(i)} - \bar{x})^2}
$$

The top adds a positive amount whenever $x$ and $y$ are both above average or both below it, and a negative amount when they disagree. The bottom measures how spread out $x$ is, which turns the total into a change in $y$ per unit of $x$. If every $x$ is the same, the bottom is zero and there is no slope to find.

### Practice: A line through three points

Three points are enough to run the formulas by hand. Take (1, 2), (2, 3) and (3, 5). The line has to compromise, since no straight line goes through all of them.

<details class="cm-steps not-content" data-walkthrough="a-line-through-three-points">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> A line through three points</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the two formulas give the slope and the intercept.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The average x is (1 + 2 + 3) / 3 = 2. The average y is (2 + 3 + 5) / 3 = 10/3, or about 3.33.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>Measured from those averages, the x values are −1, 0 and 1, and the y values are −4/3, −1/3 and 5/3.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Their products are 4/3, 0 and 5/3, which add up to 3. The squared x values are 1, 0 and 1, which add up to 2. The slope is 3 / 2 = 1.5.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The intercept is 10/3 − 1.5 × 2 = 1/3.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>The line predicts 11/6, 20/6 and 29/6 at the three points. The residuals are 1/6, −1/3 and 1/6, and their squares add up to 1/6, or about 0.17.</div></li>
</ol>
</details>

So the fitted line is $\hat{y} = 0.33 + 1.5x$. By eye, you might have gone straight through the first two points.

![Residuals of two lines](/images/machine-learning-basics/18b-residuals-of-two-lines.png)

That line gets two points right and misses the third by 1, so its total is 1. Least squares misses all three, each by a little, and its total is only about 0.17. Once they're squared, a miss of 1 costs nine times as much as a miss of 1/3, so it's worth giving up two perfect answers to avoid the big one.

## Several features

One feature rarely explains a label well. With more of them, the weights have to be worked out together, because features overlap. If larger apartments also tend to be older, the weight for size depends on how much of the difference we've already put down to age.

Separate formulas for each weight would be a mess, so we use matrices. Let $X$ hold the features, with one row per example and one column per feature. We also add a column of ones, so the intercept can be treated as one more weight. Then $Xw$ is the whole list of predictions, and $y - Xw$ is the list of residuals.

Imagine that the residuals still tended to rise with size, negative for small apartments and positive for large ones. Tilting the fit up a little would shrink the misses at both ends, so we wouldn't be at the best weights yet. At the best weights, no straight-line trend like that is left along any column. Multiply each residual by its row's value in a column, add up the products, and you get zero. Written for all the columns at once, that's $X^\top(y - Xw) = 0$. Rearranged, it becomes the **normal equation**:

$$
X^\top X\, w = X^\top y
$$

Here $X^\top$ is $X$ with its rows and columns swapped. The result is an ordinary system of linear equations, one per weight, and a computer can solve it directly.

```python
import numpy as np

def least_squares(X, y):
    X = np.column_stack([np.ones(len(X)), X])   # the ones are for the intercept
    return np.linalg.solve(X.T @ X, X.T @ y)

# The three points
print(least_squares(np.array([1, 2, 3]), np.array([2, 3, 5])))  # about [0.333, 1.5]

# Six apartments: size in square feet, age in years
X = np.array([[740, 45], [760, 40], [700, 8], [810, 5], [500, 15], [1000, 25]])
y = np.array([1500, 1600, 2000, 2200, 1500, 2400])
b, w_size, w_age = least_squares(X, y)
print(round(b), round(w_size, 2), round(w_age, 2))  # 660 2.07 -15.09
print(round(b + w_size * 750 + w_age * 5))          # 2135
```

The apartments are [the six from chapter 1](/tutorials/machine-learning-basics/learning-from-data/#features-and-labels). Their table has shrunk to three numbers. The model starts at \$660, adds about \$2.07 per square foot, and takes off about \$15 for each year of age. For the 750-square-foot, 5-year-old apartment it predicts about \$2,135. Nearest neighbors said \$1,900 after scaling, and six rows are too few to say which guess is better.

The normal equation breaks down when one column can be built from the others. Suppose the table lists size in square feet and again in square meters. You could move weight from one column to the other without changing a single prediction, so there are endless best answers and the equation can't choose. The same thing happens when there are more weights to find than rows to learn from. Library functions such as `np.linalg.lstsq` still return an answer in these cases, but they can't tell you which of two identical columns deserves the credit. Cost is a limit too. With 100,000 features, $X^\top X$ has ten billion entries.

## Gradient descent

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#gradient-descent" data-from="One learning rate has to serve every weight" data-to="crawls along the other.">Why does gradient descent take longer when features have very different scales?</p>
</aside>

Linear regression is lucky to have an exact formula. Most models later in this tutorial don't have one, and even here the formula can be too expensive. So we want a method that starts anywhere and keeps improving.

Think of the loss as the height of a landscape, with a position for every choice of weights. You're standing somewhere in fog and want to get to the bottom. You can feel which way the ground slopes under your feet, so you take a step downhill and check again. This is **gradient descent**.

The slope for one weight says how fast the loss changes when we nudge that weight and leave the others alone. Using the mean squared error as our loss $L$, calculus gives

$$
\frac{\partial L}{\partial w_j} = \frac{2}{n} \sum_{i=1}^{n} \left(\hat{y}^{(i)} - y^{(i)}\right) x^{(i)}_j
\qquad
\frac{\partial L}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} \left(\hat{y}^{(i)} - y^{(i)}\right)
$$

The symbol $\partial$ marks the slope in one direction. Each example contributes its error, now the prediction minus the label, times its feature value. That's because a nudge to $w_j$ moves that prediction by $x_j$ times as much. All the slopes together are called the **gradient**. To go downhill, we move each parameter against its slope:

$$
w_j \leftarrow w_j - \eta \frac{\partial L}{\partial w_j}
\qquad
b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

The number $\eta$ (eta) is the **learning rate**, and it sets how far we go for a given slope.

### Practice: Two gradient steps

Let's go back to the three points, (1, 2), (2, 3) and (3, 5), and pretend we don't know the formula. We start with a weight and an intercept of zero and use a learning rate of 0.1.

<details class="cm-steps not-content" data-walkthrough="two-gradient-steps">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Two gradient steps</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How the slopes of the loss move a weight and an intercept.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>With w = 0 and b = 0, every prediction is 0. Prediction minus label is −2, −3 and −5, so the mean squared error is (4 + 9 + 25) / 3 ≈ 12.67.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The slope for w is (2/3) × (−2 × 1 − 3 × 2 − 5 × 3) ≈ −15.33. The slope for b is (2/3) × (−2 − 3 − 5) ≈ −6.67.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>Both slopes are negative, so both numbers go up. The new w is 0 + 0.1 × 15.33 ≈ 1.53, and the new b is 0 + 0.1 × 6.67 ≈ 0.67.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>The errors are now about 0.20, 0.73 and 0.27, and the mean squared error has dropped to about 0.22.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>The slopes have turned positive, about 1.64 for w and 0.80 for b. The second step gives w ≈ 1.37 and b ≈ 0.59, and the mean squared error falls to about 0.07.</div></li>
</ol>
</details>

Two steps take the loss from 12.67 to 0.07. The best possible value is about 0.06, so most of the work is already done. Settling on the exact weights takes a few hundred more steps.

The learning rate has to be chosen by us, and it's easy to get wrong. To see why, hold the intercept at 1/3 and let only the weight move.

![Six steps with three learning rates](/images/machine-learning-basics/18b-learning-rates.png)

A rate of 0.01 heads the right way but is still far from 1.5 after six steps. With 0.22, each step jumps across the valley and lands higher up on the other side, so the loss keeps growing. If your loss climbs or turns into `nan`, lower the learning rate first.

### Mini-batches

Each step so far has used every training example. With ten million rows, that's a lot of work for one small move. We can estimate the slope from a random handful of rows instead, called a **mini-batch**. The estimate is a bit off, but we get to take many more steps for the same work.

### Scaling and speed

One learning rate has to serve every weight, and features on different scales make that awkward. The loss curves steeply along the weight of a widely spread feature, so the rate has to be small enough not to overshoot there. That same small rate then crawls along the other.

We made up 200 apartments with one to four bedrooms and ages from 0 to 15 years. Each plot is a map seen from above, and every ring joins weights that give the same loss.

![Gradient descent before and after scaling](/images/machine-learning-basics/18b-gradient-descent-and-scaling.png)

The intercept is already at its best value, so only the two weights move. In raw units, age holds the learning rate down to about 0.048, close to the largest that's safe. The path zigzags and needs 18 steps to remove 99% of the loss that can be removed. After [standardizing](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling) both features, the valley is nearly round. We can use a rate of 0.25, and 4 steps are enough.

Scaling doesn't change the predictions we end up with here, since the weights adjust to the new units.

## Categorical features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#categorical-features" data-from="in every row the three columns add up to 1" data-to="without changing any prediction.">Three neighborhoods, three one-hot columns and an intercept. What goes wrong?</p>
</aside>

A weighted sum needs numbers to multiply, and plenty of useful features are words. Neighborhoods and car brands are names, and you can't multiply a name by a weight.

It's tempting to number the categories. If downtown is 1, riverside is 2 and hillside is 3, though, the model has to treat hillside as three times whatever downtown is. We made up that order, and the model would take it seriously.

**One-hot encoding** gives each category its own column instead. The column holds a 1 for rows in that category and a 0 everywhere else.

| Neighborhood | downtown | riverside | hillside |
| --- | --- | --- | --- |
| Downtown | 1 | 0 | 0 |
| Riverside | 0 | 1 | 0 |
| Hillside | 0 | 0 | 1 |

Now each neighborhood can have its own weight. There's a catch if the model also has an intercept, though. Every apartment is in exactly one neighborhood, so in every row the three columns add up to 1, which is the same as the intercept's column of ones. We're back to a column that can be built from the others. You could add 100 to the intercept and take 100 off each neighborhood weight without changing any prediction.

The usual fix is to drop one column and let that category be the reference. Suppose rents average \$2,400 downtown, \$1,900 in riverside and \$1,600 in hillside, and neighborhood is the only feature. With downtown dropped, least squares gives an intercept of 2,400, a riverside weight of −500 and a hillside weight of −800. Each weight is now a difference from downtown.

Some categories have thousands of values, such as postal codes, and many of the columns will then contain only a row or two with a 1. Weights learned from so little data aren't worth much, so people often merge the rare values into an "other" column. It also gives you somewhere to put a value that never appeared in training.

## Nonlinear features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#nonlinear-features" data-from="Once the squares have been computed" data-to="we never square a weight.">How can a model that draws a curve still be called linear?</p>
</aside>

Many relationships bend, and no choice of weights will bend a straight line. We can change what we feed the model, though.

Electricity use is a good case. A home with electric heating and air conditioning uses more on cold days and on hot ones, and less in between. We made up 80 days of this.

![Two linear fits to daily electricity use](/images/machine-learning-basics/18b-a-squared-feature.png)

With temperature alone, the best line is nearly flat and tells us almost nothing. Its predictions are typically off by about 6 kWh. If we add a second column holding the temperature squared, the same least squares method gives

$$
\hat{y} = 23.5 - 1.66\,t + 0.051\,t^2
$$

where $t$ is the temperature in °C. The typical miss falls to about 2 kWh.

This is still linear regression. Once the squares have been computed, they're another column of numbers. The prediction is a weighted sum of the columns, and we never square a weight. "Linear" refers to the weights, so the normal equation and gradient descent work exactly as before.

Multiplying two features gives an **interaction**, which lets the effect of one depend on the other. An extra square foot probably adds more rent downtown than it does elsewhere. Add a column equal to size times the downtown column, and its weight becomes the extra rate per square foot that applies only downtown.

You have to think of these columns yourself. Squares also get out of hand outside the range of the data, since our curve keeps climbing past both ends, however extreme the temperature you type in. And each new column makes it easier for the model to fit the random part of the training labels, which is the main subject of the next chapter.

## Regression metrics

Once a model is fitted, we want to tell someone how good it is. The number should be easy to read, and it should reflect the mistakes they care about.

The **mean absolute error**, or MAE, is the average size of a miss. The **root mean squared error**, or RMSE, is the square root of the mean squared error. Taking the root brings it back to the units of the label, but large misses still count for more.

Suppose two apps each predict five deliveries. The first is off by 4 minutes every time. The second is off by 1 minute four times and by 16 minutes once.

| | MAE | RMSE |
| --- | --- | --- |
| Always off by 4 | 4.0 | 4.0 |
| Off by 1, 1, 1, 1 and 16 | 4.0 | 7.2 |

MAE can't tell these two apart, which is a problem if a 16-minute miss means cold food and a refund. RMSE can. On the other hand, a few freak cases can take over the RMSE and make a model look bad on ordinary days. Reporting both helps, since an RMSE far above the MAE means a few misses are much larger than the rest.

Neither number means much without knowing how hard the problem is. **R²** compares the model with [the mean baseline](/tutorials/machine-learning-basics/learning-from-data/#baselines):

$$
R^2 = 1 - \frac{\sum_i \left(y^{(i)} - \hat{y}^{(i)}\right)^2}{\sum_i \left(y^{(i)} - \bar{y}\right)^2}
$$

The bottom is the squared error you'd get by always predicting the mean. A perfect model scores 1. One that does no better than the mean scores 0, and on new data a bad model can go below 0.

R² has no units, so people like to compare it across projects, and that often misleads. Say a rent model has an RMSE of \$120. Across a whole city, where rents have a standard deviation of \$500, that's an R² of 0.94. In one neighborhood where they vary by only \$150, the same \$120 gives 0.36.

Training R² is even less trustworthy, because adding a column can never lower it. We made 30 rows with one useful feature and got a training R² of 0.55. Then we added 20 columns of random numbers, and it rose to 0.93. On 2,000 new rows, the first model scored 0.55 and the padded one −0.32. Whichever metric you pick, report it on [a test set](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets).

## Residual analysis

A single score can't tell you what kind of mistakes a model makes. Some of them are easy to fix once you see them, so it pays to plot the residuals against the prediction or against one of the features. If the model has captured what it can, they look like a shapeless band around zero. A visible pattern means something is left over.

![Three patterns in residual plots](/images/machine-learning-basics/18b-residual-patterns.png)

The curve comes from the electricity data with temperature as the only feature. The model guesses too low on cold and hot days and too high on mild ones. A squared column fixes it, as we saw.

In the funnel, misses grow with the predicted rent. One RMSE for all apartments would be too gloomy about the cheap ones and too cheerful about the expensive ones. When errors grow in proportion to the amount, predicting the logarithm of the rent often evens them out.

The last plot has one bad row. We took 25 made-up apartments and added a 26th with a rent of \$2,260 that was typed as \$226. Because least squares hates a huge miss, the line tilts toward that row, and the weight for size drops from 2.03 to 1.39 dollars per square foot.

An outlier deserves a look before you do anything about it. A typing mistake should be corrected. If it turns out to be a real apartment with a strange lease, deleting it makes the plot prettier and your error estimate less honest. Fitting once with the row and once without it shows how much it matters.

## Coefficient interpretation

People often fit a linear model because they want to know what each feature is worth. They usually call the weights **coefficients** then, and it's easy to see more in them than is there.

A coefficient describes how the prediction changes when one feature goes up by one and the other features in the model stay the same. In the model of six rents, size has a coefficient of 2.07. Among apartments of the same age, one more square foot goes with about \$2.07 more rent. Leave age out and the coefficient drops to 1.82, because the larger apartments in that table happen to be a little older, and older ones are cheaper.

Units matter as well. Measure size in square meters and the coefficient becomes about ten times larger, though nothing about apartments has changed. So you can't rank features by their raw coefficients. Standardizing first makes the comparison fairer.

### Correlated features

"Everything else the same" gets shaky when two features move together. Large apartments have more rooms, so the data contains few cases where one changes and the other doesn't.

To see the effect, we made up 60 apartments whose rent depends on size alone and gave the model both size and number of rooms. Then we refitted it 1,000 times, each time on 60 rows drawn at random from the same table, with repeats allowed. In the middle 90% of the fits, the coefficient for rooms ran from −190 to +86 dollars per room. Some versions say a room adds rent and others say it takes rent away, yet for a typical 900-square-foot apartment, the predictions stayed between \$2,051 and \$2,125. So correlated features can leave predictions in good shape while making single coefficients almost meaningless. When you do need to read the coefficients, it usually helps to drop one of the pair or combine them.

### Correlation and causation

Even a steady coefficient only says what goes together in the data. It can't tell you what would happen if you stepped in and changed something.

The classic example is that drownings go up when ice cream sales go up. We simulated a year on a busy coast where hot weather causes both and ice cream does nothing to swimmers. Using sales alone, the model says 100 more cones go with 2.4 more drowning incidents a day. That could help a forecast, but it's no reason to ban ice cream.

Once we add temperature to the model, the coefficient for 100 cones falls to −0.2, which is close to zero. Among days that are equally hot, ice cream tells us almost nothing. That worked because we had thought of the weather and measured it. With real data there can always be something you missed. The cleanest evidence comes from an experiment, where you change the feature yourself for a randomly chosen group and compare it with the rest.

## Key takeaways

- A linear model predicts with a weighted sum of the features plus an intercept. Those few parameters take the place of the training table.
- Least squares picks the parameters with the smallest total squared residual. The normal equation finds them directly, unless some columns can be built from others or there are too many features.
- Gradient descent gets there in steps, moving each weight against the slope of the loss. If the learning rate is too large, the loss grows. Scaling the features first usually saves a lot of steps.
- Categories become one-hot columns, usually with one left out. Squares and products let the model bend while staying linear in its weights.
- MAE is the average miss, and RMSE gives large misses extra say. R² compares the model with always predicting the mean, so it depends on how spread out the labels are.
- Residual plots show problems that a score hides, such as a missed curve, errors that grow with the prediction, or a single bad row.
- A coefficient assumes the other features stay put. Correlated features make it unstable, and it can't show cause by itself.

Adding squares and products makes a model more flexible, and its training error can only stay the same or go down. The next chapter looks at when that extra flexibility helps on new data and when it starts to hurt.
