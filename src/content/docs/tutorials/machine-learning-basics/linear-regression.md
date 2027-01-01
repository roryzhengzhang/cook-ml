---
title: "Linear Regression"
description: "How a few weights can stand in for a table of examples: least squares, gradient descent, one-hot and squared features, regression metrics, residual plots, and what coefficients can and can't tell you."
sidebar:
  order: 3
  label: "Linear Regression"
lastUpdated: 2026-12-31
---

In many problems, the amount we want to predict goes up or down steadily with each feature. A larger apartment usually rents for more, for example, and an older one for less. We can then predict the amount by adding up the effects of the features, with one number per feature to say how large its effect is.

**Linear regression** learns those numbers from data. Compared with nearest neighbors, it has two advantages. A prediction takes only a few multiplications, while nearest neighbors has to search the whole table every time. The numbers also tell us how much each feature is worth, which nearest neighbors can't do.

We'll find the numbers in two ways, first with a formula and then by taking small steps downhill. After that we'll prepare columns that aren't plain numbers, measure how good a fit is, and look at what the weights can and can't tell you.

## The linear model

To replace a table with a few numbers, we have to assume something about how the features and the label are related. The simplest useful assumption is that each feature pushes the prediction up or down at a steady rate, and that the pushes add up.

Taxi fares really do work this way. Say a city charges \$3 to get in, \$2 for each mile, and 50 cents for each minute stuck in traffic. A 5-mile ride with 8 minutes of traffic costs $3 + 2 \times 5 + 0.5 \times 8 = 17$ dollars.

A **linear model** has the same form, for any number of features $d$:

$$
\hat{y} = b + w_1 x_1 + w_2 x_2 + \dots + w_d x_d
$$

Each feature $x_j$ gets its own **weight** $w_j$, which says how much the prediction changes when that feature goes up by one. The **intercept** $b$ is the prediction when every feature is zero. For the taxi, that's the \$3 you owe before the car moves. This kind of calculation is called a weighted sum, and you'll often see it shortened to $\hat{y} = w \cdot x + b$.

The weights and the intercept are the model's **parameters**, the numbers that get set during training. A taxi has them printed on the door. Usually nobody knows them, and we're like a passenger with a pile of old receipts, trying to work out the rates.

With one feature, the model is a straight line, and the weight is its slope.

The assumption can be wrong, of course. For example, if the first 300 square feet of an apartment matter far more than the next 300, no single rate per square foot will be right everywhere.

## Least squares

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#least-squares" data-from="If we simply added them up" data-to="Squaring prevents that">Why does least squares square the residuals?</p>
</aside>

Real data almost never falls exactly on a line, so every line we could draw will miss some of the points. We need a way to score each line, so that we can pick the one that fits best.

The miss on one example is its **residual**, the true label minus the prediction, $y - \hat{y}$. It's positive when the label is above the line and negative when it's below. For example, if an apartment rents for \$2,000 and the line says \$1,900, the residual is \$100. If we simply added them up, a miss of +100 and a miss of −100 would cancel, and a terrible line could look perfect. Squaring prevents that, and it gives us the [squared error](/tutorials/machine-learning-basics/learning-from-data/#loss-functions) from chapter 2.

**Least squares** picks the weights and intercept with the smallest total squared error over the training set:

$$
\sum_{i=1}^{n} \left(y^{(i)} - \hat{y}^{(i)}\right)^2
$$

Here $n$ is the number of training examples, and $y^{(i)}$ and $\hat{y}^{(i)}$ are the label and the prediction for example $i$. Dividing the sum by $n$ gives the mean squared error, or MSE. The same line comes out best either way, because $n$ is the same for every line we compare.

With one feature, we can work out the answer using something we already know. Suppose the slope $w$ were fixed. Then the intercept would be one constant added to every prediction, and [the best constant under squared error is a mean](/tutorials/machine-learning-basics/learning-from-data/#baselines). Here it's the mean of $y - wx$, which gives

$$
b = \bar{y} - w\bar{x}
$$

where $\bar{x}$ and $\bar{y}$ are the averages of the feature and the label. So the best line always passes through the average point $(\bar{x}, \bar{y})$. Putting this $b$ back into the total and finding the slope that makes it smallest gives

$$
w = \frac{\sum_i (x^{(i)} - \bar{x})(y^{(i)} - \bar{y})}{\sum_i (x^{(i)} - \bar{x})^2}
$$

The top adds a positive amount whenever $x$ and $y$ are both above average or both below it, and a negative amount when they disagree. The bottom measures how spread out $x$ is, which turns the total into a change in $y$ per unit of $x$. If every $x$ is the same, the bottom is zero and there is no slope to find.

For a small case, take the points (1, 2), (2, 3) and (3, 5). The line has to compromise, since no straight line goes through all of them. The formulas give $\hat{y} = 0.33 + 1.5x$. By eye, you might have gone straight through the first two points.

![Residuals of two lines](/images/machine-learning-basics/18b-residuals-of-two-lines.png)

The line through the first two points, on the left, gets both of them right and misses the third by 1, so its total is 1. Least squares misses all three, each by a little, and its total is only about 0.17. Once they're squared, a miss of 1 costs nine times as much as a miss of 1/3, so it's worth giving up two perfect answers to avoid the big one.

## Several features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#several-features" data-from="The normal equation breaks down" data-to="than rows to learn from.">When does the normal equation have no single answer?</p>
</aside>

One feature rarely explains a label well. With more of them, the weights have to be worked out together, because features overlap. For example, if larger apartments also tend to be older, the weight for size depends on how much of the difference we've already put down to age.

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

The apartments are the six from the section on [features and labels](/tutorials/machine-learning-basics/learning-from-data/#features-and-labels). Their table has shrunk to three numbers. The model starts at \$660, adds about \$2.07 per square foot, and takes off about \$15 for each year of age. For the 750-square-foot, 5-year-old apartment it predicts about \$2,135. Nearest neighbors said \$1,900 after scaling, and six rows are too few to say which guess is better.

The normal equation breaks down when one column can be built from the others. Suppose the table lists size in square feet and again in square meters. You could move weight from one column to the other without changing a single prediction, so there are endless best answers and the equation can't choose. The same thing happens when there are more weights to find than rows to learn from. Library functions such as `np.linalg.lstsq` still return an answer in these cases, but they can't tell you which of two identical columns deserves the credit. Cost is a limit too. For example, $X^\top X$ has ten billion entries when there are 100,000 features.

## Gradient descent

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#gradient-descent" data-from="One learning rate has to serve every weight" data-to="4 steps are enough.">Why does feature scaling speed up gradient descent?</p>
</aside>

Linear regression has an exact formula. Most models later in this tutorial don't, and even here the formula can be too expensive. So we want a method that starts anywhere and keeps improving.

Think of the loss as the height of a landscape, with a position for every choice of weights. You're standing somewhere in fog and want to get to the bottom. You can feel which way the ground slopes under your feet, so you take a step downhill and check again. This is **gradient descent**.

The slope for one weight says how fast the loss changes when we nudge that weight and leave the others alone. Using the mean squared error as our loss $L$, calculus gives

$$
\frac{\partial L}{\partial w_j} = \frac{2}{n} \sum_{i=1}^{n} \left(\hat{y}^{(i)} - y^{(i)}\right) x^{(i)}_j
\qquad
\frac{\partial L}{\partial b} = \frac{2}{n} \sum_{i=1}^{n} \left(\hat{y}^{(i)} - y^{(i)}\right)
$$

The symbol $\partial$ marks the slope in one direction. Each example contributes its error, now the prediction minus the label, times its feature value. That's because a nudge to $w_j$ moves that prediction by $x_j$ times as much. All the slopes together are called the **gradient**. A positive slope means that raising the parameter raises the loss, so we lower it. With a negative slope, we raise it. Subtracting the slope does the right thing in both cases:

$$
w_j \leftarrow w_j - \eta \frac{\partial L}{\partial w_j}
\qquad
b \leftarrow b - \eta \frac{\partial L}{\partial b}
$$

The number $\eta$ (eta) is the **learning rate**, and it sets how far we go for a given slope.

Let's go back to the three points, (1, 2), (2, 3) and (3, 5), and pretend we don't know the formula. We start with a weight and an intercept of zero and use a learning rate of 0.1. Two steps take the loss from 12.67 to 0.07. The best possible value is about 0.06, so most of the work is already done. Settling on the exact weights takes a few hundred more steps.

The learning rate has to be chosen by us, and it's easy to get wrong. To see why, hold the intercept at 1/3 and let only the weight move.

![Six steps with three learning rates](/images/machine-learning-basics/18b-learning-rates.png)

A rate of 0.01 heads the right way but is still far from 1.5 after six steps. With 0.22, each step jumps across the valley and lands higher up on the other side, so the loss keeps growing. If your loss climbs or turns into `nan`, lower the learning rate first.

### Mini-batches

Each step so far has used every training example. With ten million rows, for example, that's a lot of work for one small move. A **mini-batch** is a small random set of rows, and we can estimate the slope from it instead. The estimate is a bit off, but we get to take many more steps for the same work.

### Scaling and speed

One learning rate has to serve every weight, and features on different scales make that awkward. A small change to the weight of a widely spread feature moves some predictions a lot, so the loss curves steeply in that direction and the rate has to be small enough not to overshoot. With that same small rate, the weight of a narrowly spread feature barely moves at each step.

We made up 200 apartments with one to four bedrooms and ages from 0 to 15 years. Each plot is a map seen from above, and every ring joins weights that give the same loss.

![Gradient descent before and after scaling](/images/machine-learning-basics/18b-gradient-descent-and-scaling.png)

The intercept is already at its best value, so only the two weights move. In raw units, age holds the learning rate down to about 0.048, close to the largest that's safe. The path zigzags and needs 18 steps to remove 99% of the loss that can be removed. After [standardizing](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling) both features, the valley is nearly round. We can use a rate of 0.25, and 4 steps are enough.

Scaling doesn't change the predictions we end up with here, since the weights adjust to the new units.

## Categorical features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#categorical-features" data-from="in every row the three columns add up to 1" data-to="let that category be the reference.">Why do you drop one column when one-hot encoding for a linear model?</p>
</aside>

A weighted sum needs numbers to multiply, and plenty of useful features are words, such as neighborhoods and car brands. You can't multiply a name by a weight.

It's tempting to number the categories. But suppose downtown is 1, riverside is 2 and hillside is 3. The model then has to treat hillside as three times whatever downtown is. We made up that order, but the model has no way to know that.

**One-hot encoding** gives each category its own column instead. The column holds a 1 for rows in that category and a 0 everywhere else.

| Neighborhood | downtown | riverside | hillside |
| --- | --- | --- | --- |
| Downtown | 1 | 0 | 0 |
| Riverside | 0 | 1 | 0 |
| Hillside | 0 | 0 | 1 |

Now each neighborhood can have its own weight. That causes a problem if the model also has an intercept, though. Every apartment is in exactly one neighborhood, so in every row the three columns add up to 1, which is the same as the intercept's column of ones. We're back to a column that can be built from the others. For example, you could add 100 to the intercept and take 100 off each neighborhood weight without changing any prediction.

The usual fix is to drop one column and let that category be the reference. Suppose rents average \$2,400 downtown, \$1,900 in riverside and \$1,600 in hillside, and neighborhood is the only feature. With downtown dropped, least squares gives an intercept of 2,400, a riverside weight of −500 and a hillside weight of −800. Each weight is now a difference from downtown.

Some categories have thousands of values, such as postal codes, and many of the columns will then contain only a row or two with a 1. A weight learned from one or two rows mostly reflects whatever was unusual about those rows, so people often merge the rare values into an "other" column. It also gives you somewhere to put a value that never appeared in training.

## Nonlinear features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#nonlinear-features" data-from="If we add a second column holding the temperature squared" data-to="we never square a weight.">Can linear regression fit a curve?</p>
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

Sometimes the effect of one feature depends on another. An extra square foot, for example, probably adds more rent downtown than it does elsewhere. An **interaction** is a new column that multiplies two features, and it lets the model learn a difference like this. Add a column equal to size times the downtown column, and the model becomes

$$
\hat{y} = b + w_1 \, \text{size} + w_2 \, \text{downtown} + w_3 \, (\text{size} \times \text{downtown})
$$

Elsewhere the downtown column is 0, so a square foot adds $w_1$. Downtown it adds $w_1 + w_3$, which makes $w_3$ the extra rate per square foot.

You have to think of these columns yourself. Squares also get out of hand outside the range of the data, since our curve keeps climbing past both ends, however extreme the temperature you type in. And each new column makes it easier for the model to fit the random part of the training labels, which is the main subject of the next chapter.

## Regression metrics

Once a model is fitted, someone will ask how good it is. The answer should be a number that's easy to read and reflects the mistakes they care about. Three metrics are especially common, and each one answers a slightly different question.

### Mean absolute error

The **mean absolute error**, or MAE, is the average distance between the predictions and the labels.

$$
\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \left| y^{(i)} - \hat{y}^{(i)} \right|
$$

It's the easiest metric to explain, because it's in the same units as the label. For example, an MAE of 4 minutes means a delivery estimate is off by 4 minutes on average. An average can hide a few very large misses, though.

### Root mean squared error

The **root mean squared error**, or RMSE, is the square root of the [mean squared error](#least-squares). Squaring gives large misses extra weight, and taking the root brings the result back to the units of the label.

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} \left( y^{(i)} - \hat{y}^{(i)} \right)^2}
$$

To see how it differs from MAE, suppose two apps each predict five deliveries. The first is off by 4 minutes every time. The second is off by 1 minute four times and by 16 minutes once.

| | MAE | RMSE |
| --- | --- | --- |
| Always off by 4 | 4.0 | 4.0 |
| Off by 1, 1, 1, 1 and 16 | 4.0 | 7.2 |

MAE can't tell these two apart, which is a problem if a 16-minute miss means cold food and a refund. RMSE can, because squaring makes the 16 count for far more than the 1s. On the other hand, a few freak cases can make up most of the RMSE and make a model look bad on ordinary days. Reporting both helps, since an RMSE far above the MAE means a few misses are much larger than the rest.

### R squared

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#r-squared" data-from="Training R² is even less trustworthy" data-to="the first model scored 0.55">Why can R² on the training data be misleading?</p>
</aside>

MAE and RMSE don't mean much without knowing how hard the problem is. **R squared**, written R², compares the model with [the mean baseline](/tutorials/machine-learning-basics/learning-from-data/#baselines):

$$
R^2 = 1 - \frac{\sum_i \left(y^{(i)} - \hat{y}^{(i)}\right)^2}{\sum_i \left(y^{(i)} - \bar{y}\right)^2}
$$

The bottom is the squared error you'd get by always predicting the mean, so the fraction is the share of that error the model still makes. A perfect model scores 1. One that does no better than the mean scores 0, and on new data a bad model can go below 0.

R² has no units, so people like to compare it across projects, and that often misleads. Say a rent model has an RMSE of \$120. Across a whole city, where rents have a standard deviation of \$500, that's an R² of $1 - 120^2/500^2$, or 0.94. In one neighborhood where they vary by only \$150, the same \$120 gives $1 - 120^2/150^2 = 0.36$.

Training R² is even less trustworthy, because adding a column can never lower it. Least squares could always give the new column a weight of zero and keep the old fit, so it only uses the column when that reduces the training error. We made 30 rows with one useful feature and got a training R² of 0.55. Then we added 20 columns of random numbers, and it rose to 0.93. On 2,000 new rows, the first model scored 0.55 and the padded one −0.32.

### Comparison of metrics

Here are the three metrics side by side.

| Metric | Unit | What it tells you | Watch out for |
| --- | --- | --- | --- |
| MAE | Same as the label | The average size of a miss | It can hide a few very large misses |
| RMSE | Same as the label | The typical miss, with large ones counting more | A few freak cases can dominate it |
| R² | None | How much better the model is than always predicting the mean | It depends on how spread out the labels are |

Whichever metric you pick, report it on [a test set](/tutorials/machine-learning-basics/learning-from-data/#training-and-test-sets).

## Residual analysis

A single score can't tell you what kind of mistakes a model makes. Some of them are easy to fix once you see them, so it pays to plot the residuals against the prediction or against one of the features. If the model has captured what it can, they look like a shapeless band around zero. A visible pattern means something is left over.

![Three patterns in residual plots](/images/machine-learning-basics/18b-residual-patterns.png)

The curve comes from the electricity data with temperature as the only feature. The model guesses too low on cold and hot days and too high on mild ones. A squared column fixes it, as we saw.

In the funnel, misses grow with the predicted rent. One RMSE for all apartments would overstate the typical miss for the cheap ones and understate it for the expensive ones. When errors grow in proportion to the amount, predicting the logarithm of the rent often evens them out, because the logarithm turns equal percentages into equal differences.

Turning such a prediction back into dollars takes some care. Undoing the logarithm gives something close to the median rent, and the average is usually higher, because a few expensive apartments pull it up. That's fine if you want a typical rent. If you need totals or averages to come out right, compare the converted predictions with real rents on held-out data and scale them up to match.

The last plot has one bad row. We took 25 made-up apartments and added a 26th with a rent of \$2,260 that was typed as \$226. Least squares gives a huge miss so much weight that the line tilts toward that row, and the weight for size drops from 2.03 to 1.39 dollars per square foot.

An **outlier** is a value far away from the rest, like this one. Find out where it came from before you do anything about it. A typing mistake should be corrected. If it turns out to be a real apartment with a strange lease, deleting it gives you a nicer plot and an error estimate that is too low. Fitting once with the row and once without it shows how much it matters.

## Coefficient interpretation

People often fit a linear model because they want to know what each feature is worth. They usually call the weights **coefficients** then, and it's easy to read too much into them.

A coefficient describes how the prediction changes when one feature goes up by one and the other features in the model stay the same. In the model of six rents, size has a coefficient of 2.07. Among apartments of the same age, one more square foot goes with about \$2.07 more rent. Leave age out and the coefficient drops to 1.82, because the larger apartments in that table happen to be a little older, and older ones are cheaper.

Units matter as well. For example, if you measure size in square meters, the coefficient becomes about ten times larger, though nothing about apartments has changed. So you can't rank features by their raw coefficients. If you standardize the features first, each coefficient tells you how much the rent changes when that feature goes up by one standard deviation, which is a fairer comparison.

### Correlated features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/linear-regression/#correlated-features" data-from="So correlated features can leave predictions in good shape" data-to="or combine them.">How do strongly correlated features affect a linear model?</p>
</aside>

"Everything else the same" is hard to apply when two features move together. Large apartments have more rooms, for example, so the data contains few cases where one changes and the other doesn't.

To see the effect, we made up 60 apartments whose rent depends on size alone and gave the model both size and number of rooms. Then we refitted it 1,000 times, each time on 60 rows drawn at random from the same table, with repeats allowed. In the middle 90% of the fits, the coefficient for rooms ran from −190 to +86 dollars per room. Some versions say a room adds rent and others say it takes rent away, yet for a typical 900-square-foot apartment, the predictions stayed between \$2,051 and \$2,125. When the coefficient for rooms goes up, the one for size goes down to make up for it. So correlated features can leave predictions in good shape while making single coefficients almost meaningless. When you do need to read the coefficients, it usually helps to drop one of the pair or combine them.

### Correlation and causation

Even a steady coefficient only says what goes together in the data. It can't tell you what would happen if you stepped in and changed something.

The classic example is that drownings go up when ice cream sales go up. We simulated a year on a busy coast where hot weather causes both and ice cream does nothing to swimmers. Using sales alone, the model says 100 more cones go with 2.4 more drowning incidents a day. That could help a forecast, but it's no reason to ban ice cream.

Once we add temperature to the model, the coefficient for 100 cones falls to −0.2, which is close to zero. Among days that are equally hot, ice cream tells us almost nothing. That worked because we had thought of the weather and measured it. With real data there can always be something you missed.

Adding every column you have isn't the answer either, because some of them make things worse. Suppose you want to know how much exercise lowers blood pressure, and you add body weight to the model. Part of the benefit of exercise may come through losing weight, and holding weight fixed hides that part. A column that is affected by both the feature and the label is a problem too, since adding it can create a link between them where there was none. Suppose people visit a clinic either for a sports injury or for high blood pressure. Among its patients, those without an injury mostly have high blood pressure, so exercise can seem to prevent it even if it does nothing. Good columns to add are those that influence both the feature and the label, as the weather did here.

The cleanest evidence comes from an experiment, where you change the feature yourself for a randomly chosen group and compare it with the rest. Because chance decides who is in the group, other influences such as the weather or people's habits are about the same on both sides.

## Key takeaways

- A linear model predicts with a weighted sum of the features plus an intercept. Those few parameters take the place of the training table.
- Least squares picks the parameters with the smallest total squared residual. The normal equation finds them directly, unless some columns can be built from others or there are too many features.
- Gradient descent gets there in steps, moving each weight against the slope of the loss. If the learning rate is too large, the loss grows. Scaling the features first usually saves a lot of steps.
- Categories become one-hot columns, usually with one left out. Squares and products let the model bend while staying linear in its weights.
- MAE is the average miss, and RMSE gives large misses extra weight. R² compares the model with always predicting the mean, so it depends on how spread out the labels are.
- Residual plots show problems that a score hides, such as a missed curve, errors that grow with the prediction, or a single bad row.
- A coefficient assumes the other features stay put. Correlated features make it unstable, and it can't show cause by itself.
