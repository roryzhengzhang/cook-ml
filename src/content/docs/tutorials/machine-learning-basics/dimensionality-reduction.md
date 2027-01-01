---
title: "Dimensionality Reduction"
description: "How to describe data with fewer numbers: the curse of dimensionality, principal component analysis, explained variance, reconstruction, and t-SNE and UMAP maps."
sidebar:
  order: 10
  label: "Dimensionality Reduction"
lastUpdated: 2026-12-31
---

Tables tend to get wider over time, because recording one more column is cheap. The trouble shows up later. Nobody can plot two hundred columns, models take longer to train on them, and plenty of the columns turn out to say nearly the same thing.

That repetition gives us a way out. When two columns rise and fall together, one number can often do the job of both. **Dimensionality reduction** replaces many features with a few new ones while trying to keep what matters in the data. The number of features is also called the number of **dimensions**, which is where the name comes from.

"What matters" depends on the job. To shrink a table, you might keep the directions where the examples differ most. If you want a picture, it may be enough that similar examples end up next to each other. We'll look at one method for the first job and two for the second, and at what each of them throws away.

## The curse of dimensionality

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/dimensionality-reduction/#the-curse-of-dimensionality" data-from="Distances also start to look alike." data-to="it's hardly nearer than anything else.">Why does nearest neighbors struggle when there are 100 unrelated features?</p>
</aside>

Extra features seem harmless, since a model could always ignore the useless ones. But many methods rely on examples being close to each other, and closeness gets harder to come by as features are added. The name for this family of problems is the **curse of dimensionality**.

Part of it is just how fast space grows. Suppose every feature runs from 0 to 1 and the data is spread evenly. We want a box around a new point that catches 1% of the examples. With one feature, the box covers 1% of the range. With two, its sides have to be 0.1 long, because $0.1 \times 0.1 = 0.01$. For $d$ features the side is

$$
0.01^{1/d}
$$

and at $d = 10$ that comes to 0.63. Our "local" neighborhood now stretches across 63% of every feature. The examples inside it aren't very similar to the new point at all.

![Space and distance with more features](/images/machine-learning-basics/18j-curse-of-dimensionality.png)

Distances also start to look alike. We scattered 1,000 random points in a cube and measured how far each was from a new point, then repeated this for 200 new points. With 2 features, the nearest point was on average only 3% as far away as a typical one. With 100 features it was 82% as far. There is still a nearest neighbor, but it's hardly nearer than anything else.

This is bad news for [nearest neighbors](/tutorials/machine-learning-basics/learning-from-data/#nearest-neighbors), and for clustering methods that use distance. A column that has nothing to do with the label makes it worse, because it adds its own random differences to every distance.

Real data is usually kinder than random points in a cube. Its features are related, so the examples fill only a small part of the space. In a photo, for instance, neighboring pixels tend to have similar brightness. That leaves room to describe the data with fewer numbers.

## Principal component analysis

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/dimensionality-reduction/#principal-component-analysis" data-from="This may sound like least squares" data-to="at a right angle to the line.">How is the first principal component different from a regression line?</p>
</aside>

When features overlap, we could simply delete some of them. That's easy, but anything only those columns knew is gone. **Principal component analysis**, or PCA, builds new features by blending the old ones, and it puts as much of the variation as it can into the first few.

Height and arm span are a good pair to try it on. Tall people usually have long arms, so the two columns mostly repeat each other. We made up 80 people like this.

![Direction of most variation](/images/machine-learning-basics/18j-direction-of-most-variation.png)

The points lie close to a slanted line. If you know where someone falls along that line, you know roughly how tall they are and how far they can reach. The second number, how far they sit to the side of the line, is small for almost everyone.

PCA finds this line by looking for the direction in which the points are most spread out. First it subtracts each feature's mean, so the cloud is centered at zero. A direction is a list of weights $v$, one per feature, scaled so that the squares of the weights add up to 1. Drawn as an arrow, it then has length 1. The position of an example along that direction is

$$
s = v \cdot (x - \bar{x})
$$

where $\bar{x}$ holds the feature means. Turn the line through every angle and the variance of these positions goes up and down, as in the plot on the right. The angle with the highest variance gives the **first principal component**. For our 80 people it is at 48 degrees, so height and arm span get nearly equal weight.

There is another way to look at the same line. Replacing each person by their position on the line moves the point a little, and those moves are the thin segments in the plot. The line with the most variance is also the one that makes the sum of their squared lengths smallest. To see why, think of a right triangle. Its long side runs from the average to the person, and the other two sides are the part along the line and the part off to the side. The long side stays the same however we turn the line, so by Pythagoras, when the squared part along the line grows, the squared part to the side has to shrink by the same amount.

This may sound like [least squares](/tutorials/machine-learning-basics/linear-regression/#least-squares), but regression measures misses straight up and down, in the label. PCA has no label, so it measures them at a right angle to the line.

With more than two features we can keep going. The second component is the direction with the most variance among those perpendicular to the first. The third is perpendicular to both, and so on. There can be as many components as features, and their positions are uncorrelated with each other in the data we fitted.

Nobody has to try every angle, because the directions can be computed from the [covariance matrix](/tutorials/machine-learning-basics/naive-bayes/#gaussian-discriminant-analysis) we used in chapter 6. Its entry for a pair of features is their **covariance**, which says how much the two move together. You multiply their centered values for each example, add up the products and divide by $n - 1$. With the variances on the diagonal, the whole matrix is

$$
S = \frac{1}{n-1} X_c^\top X_c
$$

where $X_c$ is the feature matrix after subtracting the means. The principal components are its **eigenvectors**, the directions that $S$ stretches without turning. In symbols,

$$
S v = \lambda v
$$

and the stretch factor $\lambda$, called the **eigenvalue**, is exactly the variance along $v$. Earlier chapters used the same letter for the strength of a penalty, and the two are unrelated.

The result also depends on the units. If we recorded arm span in meters and left height in centimeters, arm span would barely vary at all, and the first component would be almost pure height. [Standardizing](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling) the features first is the usual fix when their units differ. When they already share a unit, as pixels do, you can leave them alone.

### Practice: PCA on a few points

Here is the whole calculation for five people. Their heights and arm spans, in centimeters, are (166, 168), (168, 166), (170, 170), (172, 174) and (174, 172). The numbers are made up so that the arithmetic stays clean.

<details class="cm-steps not-content" data-walkthrough="pca-on-a-few-points">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Two features into one</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How PCA finds the direction where five people differ most.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The average height is 170 and the average arm span is 170. Subtracting them leaves (−4, −2), (−2, −4), (0, 0), (2, 4) and (4, 2).</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The squared heights add up to 16 + 4 + 0 + 4 + 16 = 40, and dividing by n − 1 = 4 gives a variance of 10. Arm span gives 10 as well.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The products of height and arm span add up to 8 + 8 + 0 + 8 + 8 = 32, so the covariance is 32 / 4 = 8.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Both features have the same variance, so the best line gives them weights of equal size. The covariance is positive, meaning the two rise together, so the weights also share a sign and the line points along (1, 1). With a covariance of −8 it would have been (1, −1). The squares of those weights add up to 2, so we divide both by √2 ≈ 1.414 and get (0.707, 0.707), whose squares add up to 1.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>A person's position on this line is 0.707 times the sum of their two centered values. The five positions are −4.24, −4.24, 0, 4.24 and 4.24.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 6</span>The squared positions are 18, 18, 0, 18 and 18. They add up to 72, and 72 / 4 = 18 is the variance along the line.</div></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 7</span>The perpendicular direction is (0.707, −0.707). Positions along it are −1.41, 1.41, 0, −1.41 and 1.41, and their variance is 8 / 4 = 2.</div></li>
</ol>
</details>

The variance is 18 along the first direction and only 2 along the second. Each original feature had a variance of 10, and the total is 20 either way. PCA has moved most of it into one number.

In NumPy, `eigh` finds the eigenvectors of a matrix like $S$, which stays the same when you swap its rows and columns. They come back from smallest eigenvalue to largest, so we reverse the order.

```python
import numpy as np

def pca(X, k):
    mean = X.mean(axis=0)
    S = np.cov(X - mean, rowvar=False)
    variances, directions = np.linalg.eigh(S)
    order = np.argsort(variances)[::-1]
    return mean, directions[:, order[:k]], variances[order]

X = np.array([[166, 168], [168, 166], [170, 170], [172, 174], [174, 172]])
mean, V, variances = pca(X, k=1)
V = V * np.sign(V[0])                    # the sign is arbitrary, make it positive

positions = (X - mean) @ V
print(variances.round(2))                # [18.  2.]
print(V.ravel().round(3))                # [0.707 0.707]
print(positions.ravel().round(2))        # [-4.24 -4.24  0.    4.24  4.24]

rebuilt = mean + positions @ V.T
print(rebuilt.round(1)[0])               # [167. 167.]
```

The sign line is there because a line has no front or back. If $v$ is a principal direction, so is $-v$, and two libraries may give you opposite signs for the same data. The last two lines turn one number back into two.

<details class="cm-collapse" id="pca-through-svd">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">PCA through SVD</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

PCA can also be computed without building the covariance matrix. We can factor the centered table $X_c$ itself with the **singular value decomposition**, or SVD, which writes any matrix as

$$
X_c = U D V^\top
$$

The columns of $U$ have length 1 and are perpendicular to each other, and so are the columns of $V$. $D$ is zero everywhere except on its diagonal, which holds the **singular values** in decreasing order.

To see the link to PCA, put this into the covariance matrix. Because $U^\top U$ is the identity matrix, $U$ drops out.

$$
S = \frac{1}{n-1} X_c^\top X_c = V \, \frac{D^2}{n-1} \, V^\top
$$

So the columns of $V$ are the eigenvectors of $S$, which makes them the principal directions. The variance along direction $j$ is $D_{jj}^2/(n-1)$, and the positions of all the examples are $X_c V = U D$.

In the practice example, the singular values are $\sqrt{72} \approx 8.49$ and $\sqrt{8} \approx 2.83$. Squaring them and dividing by 4 gives back 18 and 2.

Skipping the covariance matrix avoids some rounding error, since squaring the data makes small values even smaller next to large ones. It also saves memory when there are far more columns than rows, because the covariance matrix has a row and a column for every feature. When rows far outnumber columns, though, that matrix is small and going through it is often faster. scikit-learn does so by default for the digits in the next section.

</details>

## Explained variance

Before we can drop components, we need to know how much each one carries. PCA gives us the variance along every component, and dividing by the total turns those into shares. They're called the **explained variance ratios**.

For the five people, the first component has $18 / (18 + 2) = 90\%$ of the variance. We could store one number per person and keep 90% of the spread.

Images make a better test because they have many more features. We'll use the 1,797 [handwritten digits](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) from chapter 4. Each scan is 8 pixels by 8, so it has 64 features, and a pixel's value runs from 0 for blank to 16 for full ink.

| Components kept | Share of variance |
| --- | --- |
| 2 | 28.5% |
| 5 | 54.5% |
| 10 | 73.8% |
| 20 | 89.4% |
| 30 | 95.9% |
| 64 | 100% |

Less than half of the components hold almost all the variance. The later ones add very little, partly because the corners of these images are nearly always blank.

People often keep enough components to reach 90% or 95%. Here that means 21 or 29. Those cutoffs are habits, and nothing in the data picks them out. You can also plot the shares in order and look for a place where they level off, though with real data the curve often has no clear bend. For a picture you'll keep two components whatever their share is, and then you should say how much they leave out. If the components feed another model, its validation score is a better guide than any of this.

Variance only measures spread. A noisy sensor can vary a great deal without telling you anything useful, and PCA will still give it a component.

## Reconstruction

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/dimensionality-reduction/#reconstruction" data-from="The squared error of the reconstruction" data-to="the other 10.6%.">If 20 components keep 89.4% of the variance, how large is the reconstruction error?</p>
</aside>

A percentage doesn't tell you what was lost. To see that, we can turn the few numbers we kept back into a full example and compare it with the original. This is called **reconstruction**.

Start from the average of all the examples and move along each direction by the position we stored. With $k$ components,

$$
\hat{x} = \bar{x} + s_1 v_1 + s_2 v_2 + \dots + s_k v_k
$$

where $s_j$ is the position along component $v_j$. The first person in the practice example had a position of −4.24. Moving that far along (0.707, 0.707) from (170, 170) lands on (167, 167). The real person was (166, 168), so we're off by 1 cm in each. The second person, (168, 166), is rebuilt as (167, 167) too. What told them apart was in the component we dropped.

The same thing works on the digits. Every image starts as the average of all the scans, and each component adds or removes ink in its own pattern.

![Handwritten digits rebuilt from a few components](/images/machine-learning-basics/18j-rebuilt-digits.png)

Two components give little more than a smudge. By 20 the 3, the 4 and the 8 are all readable, if a bit soft. With all 64 we get the original back exactly, because nothing was dropped.

The squared error of the reconstruction is tied directly to explained variance. Twenty components keep 89.4% of the variance, and the squared error left over is the other 10.6%. No other set of 20 directions would give a smaller squared error on these images.

Keeping only 20 components saves space, too. The full table has $1797 \times 64 = 115{,}008$ numbers. Twenty positions per image, plus the 20 directions and the mean, take 37,284. That's about a third as many.

PCA can only add up fixed patterns, and that limits it. If the same digit is shifted one pixel to the right, it's the same shape to us, but PCA may need several components to describe the move.

<details class="cm-collapse" id="matrix-factorization-for-recommendations">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Matrix factorization for recommendations</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

PCA stores a big table as a few numbers per row and a few numbers per column. Recommendation systems use the same idea on a table of ratings, where the goal is to fill in the blanks. Here is a made-up one.

| | Action 1 | Action 2 | Romance 1 | Romance 2 |
| --- | --- | --- | --- | --- |
| Ana | 5 | 4 | 1 | ? |
| Ben | 4 | 5 | ? | 2 |
| Cara | 1 | ? | 5 | 4 |
| Dev | 2 | 1 | 4 | 5 |

Ordinary PCA needs every cell, so **matrix factorization** fits the known cells only. Give each person $i$ a short list of numbers $p_i$ and each movie $j$ a list $q_j$, and predict

$$
\hat{r}_{ij} = \mu + p_i \cdot q_j
$$

where $\mu$ is the average of the known ratings. The numbers are chosen to make the squared error on the known cells small, usually with a [ridge penalty](/tutorials/machine-learning-basics/generalization/#ridge-regression) because most people rate very few movies. One way to fit them is to hold the movies fixed and solve for the people, then swap, and repeat.

We did this with one number per person and per movie. The average rating is 3.31. Ana came out at −1.18 and Ben at −0.99, with Cara at 1.38 and Dev at 1.23. The two action movies got −1.27 and −1.34, and the romances 1.21 and 0.96. Without being told about genres, the program found a scale that runs from action to romance because that explained the ratings.

Ana's missing rating for the second romance is predicted as $3.31 + (-1.18)(0.96) \approx 2.2$. She probably won't enjoy it.

A new movie with no ratings has nothing to fit, so this method can't place it. That is called the cold start problem.

</details>

## PCA before a model

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/dimensionality-reduction/#pca-before-a-model" data-from="Most of the variation is about overall body size" data-to="gets 93% by itself.">Can a component with only 7% of the variance matter more than one with 93%?</p>
</aside>

A model with fewer inputs trains faster and has fewer weights to fit. Dropping the smallest components can also remove some noise. So it's common to run PCA first and hand the positions to another model.

PCA learns its means and directions from data, which makes it part of the model. Fit it on the training set only, then use those same means and directions to transform the test set. Fitting it on everything is a form of [data leakage](/tutorials/machine-learning-basics/generalization/#data-leakage), even though no labels are involved, because the test examples helped choose the features. Inside [cross validation](/tutorials/machine-learning-basics/generalization/#cross-validation), PCA has to be fitted again for each fold.

We tried this on the digits. A quarter of the images were held back for testing, and the other 1,347 went through 5-fold cross validation with a nearest neighbor model and $k = 5$.

| Components | Cross-validated accuracy |
| --- | --- |
| 2 | 64.1% |
| 5 | 90.9% |
| 10 | 97.2% |
| 20 | 98.3% |
| 30 | 98.4% |
| 64 | 98.3% |

Past 20 components there is nothing left to gain. On the 450 test images, the 20-component version got 439 right and the raw pixels got 441, which is too close to call. We cut the inputs by more than two thirds and lost next to nothing, but we didn't gain accuracy either. That's common.

It can go much worse. PCA never sees the labels, so it has no idea which differences you care about. Suppose swimmers tend to have a long reach for their height, and we want to pick them out from height and arm span. In this made-up data, they do stand apart.

![Groups that the first component mixes together](/images/machine-learning-basics/18j-discarded-label-information.png)

Most of the variation is about overall body size, and swimmers come in all sizes. What sets them apart is how far they sit to the side of the line. The first component holds 93% of the variance. Logistic regression on that component alone gets 62% of the test people right, against 98% with both features. The second component, with only 7% of the variance, gets 93% by itself.

So treat the number of components as a [hyperparameter](/tutorials/machine-learning-basics/generalization/#hyperparameter-search), and always try the model without PCA. If overfitting is the worry, a ridge penalty is often the safer tool, since it shrinks weights while looking at the labels.

A model built on components is also harder to explain than one built on the original features. A weight on "0.4 times income minus 0.3 times age plus 18 other things" means little to anyone.

## t-SNE and UMAP

Sometimes all we want is a picture, to see whether the data has groups or to spot examples that look out of place. Two principal components may not be enough for that. They kept 28.5% of the variance in the digits, and the map they give has several digits piled on top of each other.

**t-SNE** gives up on preserving large distances and concentrates on neighbors. Every example gives each of the others a share between 0 and 1, and its shares add up to 1. Close examples get large shares and distant ones get almost none. It does something similar for the points on a flat map. The map has far less room than 64 dimensions, though, and points that were only moderately far apart would get crowded together. So the map's shares follow a slightly different rule, which lets those points sit farther apart. Then t-SNE moves the points on the map by [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent) until the two sets of shares agree as well as they can. Examples that were neighbors in 64 dimensions should end up as neighbors on the map.

![PCA and t-SNE maps](/images/machine-learning-basics/18j-pca-and-t-sne-maps.png)

On the digits it does this very well, even though it never saw the labels. We only used them to color the points. In the t-SNE map, the nearest neighbor of an image shows the same digit 98.8% of the time. In the PCA map that falls to 58.7%.

The main setting is the **perplexity**, which is roughly how many neighbors get a real share from each example. We used 30, and values between 5 and 50 are typical. A low one can break a single group into scattered clumps, even when the data is pure noise. The result also depends on the starting layout, so run it a few times with different settings before you believe a pattern.

**UMAP** works in a similar spirit. It links each example to its nearest neighbors and looks for a flat layout that keeps those links short while pushing unlinked examples apart. One setting, `n_neighbors`, plays much the same role as perplexity. Another, `min_dist`, controls how tightly points may be packed. UMAP is usually faster on large datasets, and it can place new examples on an existing map, which standard t-SNE can't.

Both kinds of map are easy to read too much into. The lower plots show three made-up groups with 10 features each. The wide group is spread out four times as much as the tight one. Their centers are 15 apart, and the far group's center is another 75 beyond the wide one. PCA shows all of that. In the t-SNE map the groups are nearly the same size, and the longer gap is less than twice the shorter one when it should be five times as long.

That happens because t-SNE adjusts its idea of "close" to each example. In a crowded area only very near points count, while in a sparse one the reach is longer, so tight and wide groups come out looking alike. Distant points get almost no share either way, and the map has little reason to put them at the right distance. The size of an island and the space around it don't tell you much. Even the number of islands is uncertain. The digit 1 comes out in separate pieces here, and the map alone can't say whether those are truly different ways of writing it.

Use these maps to get ideas, then check the ideas on the original features. It's best not to run a clustering method on the map itself and call the islands real groups. If you need fewer features for a model, PCA is the better place to start.

## Key takeaways

- With many features, a neighborhood has to be very wide to hold even a few examples, and all distances start to look similar. Real data suffers less when its features are related.
- PCA finds the directions along which the data varies most. Center the features first, and standardize them if their units differ.
- Explained variance tells you how much spread the kept components hold. In the digits, 20 of 64 components hold 89.4%.
- To rebuild an example, start from the average of the data and move along each kept direction by the stored position. The share of squared error you're left with is the share of variance you dropped.
- Fit PCA on training data only. It ignores the label, so a component with little variance may be the one your model needed.
- t-SNE and UMAP make maps that keep neighbors together. Don't read meaning into the size of an island or the gap between two of them.

PCA builds new features by adding up old ones, and it chooses them without knowing what they're for. The next chapter's models learn their own features while they learn to predict, so the label gets a say.
