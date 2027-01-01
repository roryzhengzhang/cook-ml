---
title: "Clustering"
description: "How to find groups in data without labels: K-means, Gaussian mixtures, hierarchical clustering and DBSCAN, and how to tell whether the groups mean anything."
sidebar:
  order: 12
  label: "Clustering"
lastUpdated: 2026-12-31
---

Labeling data takes time and money, because somebody has to read the emails, examine the scans or wait a year to see who cancels. A lot of the time nobody has done any of that, and all you have is a big table of features. There may still be something to find in it, because similar cases often bunch together.

Clustering looks for those bunches. The section on [types of learning](/tutorials/machine-learning-basics/learning-from-data/#types-of-learning) introduced it as a kind of unsupervised learning, where no column tells us the answer. That makes it easy to get going, but it's hard to know when you're done. Most clustering methods will hand you groups no matter what, and there's no test set to say whether they're the right ones.

This chapter covers four methods, each with its own definition of a group. We'll spend the most time on K-means, which is the one people usually try first. The last section is about deciding whether to believe the result.

## Grouping without labels

A table with thousands of rows is too much to take in one row at a time. If the rows fall into a handful of groups, you can describe each group instead, and maybe treat each one differently. For example, a store might send one offer to its regulars and another to people who come twice a year and spend a lot. Biologists use the same idea to sort thousands of cells into types.

What makes this odd is that there is no right answer to check. Ask one person to sort a store's customers and you might get bargain hunters and big spenders. Someone else would split them into weekday and weekend shoppers. Both are sensible, and which one is better depends on what you plan to do with the groups.

A clustering method groups customers only by the columns we hand it, so by choosing the features we also decide what counts as similar. In this chapter we'll use two features, the number of visits per month and the average amount spent per visit. We made up 120 customers for this, and since we built them from four kinds of shopper, we'll know when a method gets it wrong. With real data you usually can't check.

Spending varies by more than a hundred dollars and visits by about ten, so raw distances would mostly ignore the visits. We [standardize](/tutorials/machine-learning-basics/learning-from-data/#feature-scaling) both columns before clustering and turn the results back into visits and dollars for the plots.

## K-means

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#k-means" data-from="Assigning a point to its nearest center can only lower" data-to="the process has to stop.">Why is K-means guaranteed to stop?</p>
</aside>

A simple way to describe a group is by its average member. If each group has a typical customer, then everyone should belong to the group whose typical customer they most resemble. But averages and groups depend on each other. You need the groups to compute the averages, and you need the averages to form the groups.

**K-means** gets around this by guessing. Pick $k$ starting positions, called **centers**, and then repeat two steps.

1. Assign every point to its nearest center.
2. Move each center to the mean of the points assigned to it.

When a round changes nobody's group, you're done. Here $k$ is the number of clusters, and we have to choose it ourselves. It has nothing to do with the $k$ in k-nearest neighbors, despite the name.

![K-means on 120 customers](/images/machine-learning-basics/18i-k-means-rounds.png)

The figure shows one run from start to finish. It starts badly, with two centers in the same bunch and none near the customers who come often and spend little. After one round the groups still make no sense. But the centers have started to slide, and by the seventh round each one sits in the middle of its own bunch. One group visits about 10 times a month and spends around \$20. Another comes twice and spends around \$126. Those averages are what you'd show to someone who wants to know what the clusters are.

Both steps lower the same quantity, the total squared distance from the points to their centers. Write $\mu_j$ for center $j$ and $c_i$ for the cluster that point $i$ belongs to. The total is

$$
J = \sum_{i=1}^{n} \left\lVert x^{(i)} - \mu_{c_i} \right\rVert^2
$$

The double bars mean the length of the difference, so each term is an ordinary squared Euclidean distance. Assigning a point to its nearest center can only lower its term. Moving a center to the mean helps too, because the mean is the [best single guess under squared error](/tutorials/machine-learning-basics/learning-from-data/#baselines). Since $J$ never goes up and there are only so many ways to split the points, the process has to stop.

The two steps translate almost directly into NumPy. Here they sort the numbers 1, 2, 3, 10, 11 and 12 into two clusters, with both centers starting on the left, at 1 and 2.

```python
import numpy as np

def kmeans(X, centers):
    labels = None
    while True:
        d2 = ((X[:, None] - centers) ** 2).sum(axis=2)   # one row per point
        new_labels = d2.argmin(axis=1)
        if labels is not None and (new_labels == labels).all():
            total = d2[np.arange(len(X)), labels].sum()
            return labels, centers, total
        labels = new_labels
        centers = np.array([X[labels == j].mean(axis=0)
                            for j in range(len(centers))])

X = np.array([[1.], [2.], [3.], [10.], [11.], [12.]])
labels, centers, total = kmeans(X, centers=np.array([[1.], [2.]]))
print(labels)                  # [0 0 0 1 1 1]
print(centers.ravel(), total)  # [ 2. 11.] 4.0
```

This short version breaks if a center ends up with no points, because there is nothing to average. Libraries handle that by moving the empty center somewhere else.

K-means is fast, even on large tables, but its idea of a cluster is narrow. The border between two clusters always falls halfway between their centers, so a wide group next to a tight one loses some of its outer points. K-means works best when the groups are roughly round and about equally spread out. Outliers are a problem too, since one extreme point can pull a mean a long way.

## Initialization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#initialization" data-from="Neither step ever looks at a completely different arrangement" data-to="keep the run with the smallest">Why does K-means depend on its starting centers, and what can you do about it?</p>
</aside>

K-means only ever makes small improvements to whatever it was given. It stops when neither step helps, and that can happen well short of the best grouping.

![Two final results from different starts](/images/machine-learning-basics/18i-two-starts.png)

The left panel shows the best grouping. In the right panel, one center is stuck between two bunches and covers both, while two others share a bunch that only needed one. It would be better to send one of that pair over to help. But to get there, a center would have to cross empty space, and $J$ would get worse along the way. Neither step ever looks at a completely different arrangement like that, so the result depends on where the centers started.

On our customers, we started 1,000 runs from four randomly chosen customers each. About 21% of them got stuck in a bad result. The fix is to run the method many times and keep the run with the smallest $J$. You can compare runs this way because they all use the same data and the same $k$.

You can also start more carefully. **K-means++** spreads the starting centers out. The first is a random point. Each later one is also drawn at random, but a point's chance of being picked is proportional to its squared distance from the nearest center so far. Take the six numbers again and suppose the first center lands on 1. The squared distances are 0, 1, 4, 81, 100 and 121, which add up to 307, and 302 of that belongs to 10, 11 and 12. That gives a $302/307$ chance, about 98%, that the second center is one of those three.

Picking the farthest point every time sounds even better, but the farthest point is often an outlier. With a random draw, all the points in a distant bunch add to its chance, so a single outlier is less likely to be picked. On the customers, K-means++ cut the share of bad runs from 21% to about 6%. That isn't zero, so people still use several starts.

## The number of clusters

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#the-number-of-clusters" data-from="What you can look for is the place" data-to="than to the next one over.">How do you choose the number of clusters?</p>
</aside>

K-means asks for the number of clusters up front, and often that's one of the things you hoped the data would tell you. We can't just compare $J$ for different values of $k$ and take the lowest. The best total for five centers can't be worse than the best total for four, because adding a fifth to those four does no harm. In the extreme, every point gets its own center and the total is zero.

What you can look for is the place where extra clusters stop helping much. Plot $J$ against $k$ and there's sometimes a bend, called the **elbow**.

![Two ways to choose the number of clusters](/images/machine-learning-basics/18i-number-of-clusters.png)

Going from three clusters to four drops the total from 64.4 to 18.5. A fifth only brings it down to 15.9, because all it can do is cut a real group in two. So the elbow points to four. With messier data the curve often bends so gently that two people would pick different spots.

The **silhouette** score asks a more direct question, which is whether points are closer to their own cluster than to the next one over. For each point, let $a$ be its average distance to the other members of its cluster. Let $b$ be its average distance to the points of the nearest other cluster. Then

$$
s = \frac{b - a}{\max(a, b)}
$$

Dividing by the larger of the two keeps the score between −1 and 1. A score near 1 means the point is much closer to its own group than to any other. Around 0 it sits on a border, and below 0 it would be closer to the neighbors. Take the number 3 from the six we [clustered with K-means](#k-means). Its average distance to 1 and 2 is 1.5, and to 10, 11 and 12 it's 8, so it scores $6.5/8 \approx 0.81$.

Averaged over all 120 customers, the silhouette peaks at four clusters with 0.70. Like K-means, it prefers compact, round groups, and it will mark down a long thin cluster that is perfectly real. It also can't score $k = 1$, since there is no other cluster to compare with, so it never gets to say that there's only one group.

Neither number takes into account what the clusters are for. If a store has the staff to run three campaigns, three slightly rougher groups may be the better choice.

## Gaussian mixtures

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#gaussian-mixtures" data-from="Many points sit between groups" data-to="have to be worked out together.">How does a Gaussian mixture differ from K-means?</p>
</aside>

Many points sit between groups, and putting each one fully into a single group hides that uncertainty. K-means also measures distance the same way for every cluster, even when one is tight and another is spread out.

A **Gaussian mixture** deals with both by describing each cluster as a bell curve, the same kind we fitted to each class in [Gaussian discriminant analysis](/tutorials/machine-learning-basics/naive-bayes/#gaussian-discriminant-analysis). Back then the labels told us which points to use for which curve. Now there are no labels, so the curves and the memberships have to be worked out together.

The model says that each point was made by first picking a cluster at random and then drawing from that cluster's curve. With one feature, the density of $x$ is

$$
p(x) = \sum_{j=1}^{k} \pi_j \, \mathcal{N}(x \mid \mu_j, \sigma_j)
$$

Here $\mathcal{N}(x \mid \mu_j, \sigma_j)$ is the height at $x$ of a bell curve with mean $\mu_j$ and standard deviation $\sigma_j$. The weight $\pi_j$ is the share of points that come from cluster $j$, and the weights add up to 1. It's just a name here, unrelated to 3.14.

Given the curves, [Bayes' rule](/tutorials/machine-learning-basics/naive-bayes/#bayes-rule) turns them into memberships. Suppose a store's quick trips average \$20 with a standard deviation of \$5, and its weekly shops average \$50 with a standard deviation of \$10. Both are equally common. Which kind of trip is a \$32 basket? K-means would say a quick trip, since 32 is closer to 20 than to 50.

The bell curves see it differently. For quick trips, \$32 is 2.4 standard deviations above the mean, which is unusual. It's only 1.8 below the mean for weekly shops. The heights of the two curves at 32 are about 0.0045 and 0.0079, so the membership in weekly shops is

$$
\frac{0.5 \times 0.0079}{0.5 \times 0.0045 + 0.5 \times 0.0079} \approx 0.64
$$

and the other 36% goes to quick trips. This is called **soft clustering**. If you need a single answer you can still take the larger share, but now you know it was close.

With several features, each cluster gets a covariance matrix in place of a single standard deviation. That lets clusters be stretched or tilted. It also means many more numbers to estimate, so a mixture with lots of features and few rows can overfit.

The number of clusters is still yours to choose, and the likelihood of the training data is no guide, since it tends to keep rising as you add curves. Because the model gives a density for any point, you can score it on held-out rows and keep the number that does best there. Another common choice is the **Bayesian information criterion**, or BIC. It combines the training likelihood with a penalty for every parameter, so an extra curve has to improve the fit enough to make up for the numbers it adds. As libraries usually define it, lower is better.

<details class="cm-collapse" id="expectation-maximization">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Expectation maximization</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Fitting a mixture has the same circular problem as K-means, and the usual solution has the same shape. **Expectation maximization**, or EM, starts from a guess at the curves and repeats two steps.

The E-step computes how much each point belongs to each cluster, using the current curves. We write $r_{ij}$ for the share of point $i$ that goes to cluster $j$.

$$
r_{ij} = \frac{\pi_j \, \mathcal{N}(x^{(i)} \mid \mu_j, \sigma_j)}{\sum_{l=1}^{k} \pi_l \, \mathcal{N}(x^{(i)} \mid \mu_l, \sigma_l)}
$$

The M-step refits the curves, counting each point as a fraction of a point in every cluster. With $n_j = \sum_i r_{ij}$ as the effective number of points in cluster $j$,

$$
\mu_j = \frac{1}{n_j} \sum_{i=1}^{n} r_{ij} \, x^{(i)} \qquad
\sigma_j^2 = \frac{1}{n_j} \sum_{i=1}^{n} r_{ij} \left(x^{(i)} - \mu_j\right)^2 \qquad
\pi_j = \frac{n_j}{n}
$$

These are ordinary means, variances and proportions, with weights. The goal is the same as in logistic regression, to find the parameters with the [maximum likelihood](/tutorials/machine-learning-basics/logistic-regression/#maximum-likelihood). Each round of EM leaves the likelihood of the data the same or higher. Like K-means, EM can settle on a result that isn't the best one, so it also needs several starts.

Force every cluster to have the same round, very narrow curve and the shares become almost all 0 or 1. At that point EM turns into K-means.

Leaving the widths completely free causes a problem. A curve can center itself on a single point and shrink, and as its width goes to zero its height at that point goes to infinity. The likelihood goes up and up, but a cluster built around one point tells you nothing. Libraries avoid this by adding a small amount to every variance.

</details>

## Hierarchical clustering

Sometimes you want to see groups at several levels at once, the way a country splits into regions and then into towns. K-means gives you one level. Ask it for five clusters instead of four and it starts over, and the new groups don't have to fit inside the old ones.

**Hierarchical clustering** builds all the levels in one pass. Every point starts as its own cluster. Then the two closest clusters merge, over and over, until only one is left.

To find the closest pair, we need a distance between clusters, and a cluster has many points to measure from. The **linkage** is the rule that turns the distances between points into one distance between clusters. Single linkage takes the distance between their two nearest members. Complete linkage uses the two farthest ones. Average linkage, as you'd expect, takes the mean over all the pairs between them. For clusters $A$ and $B$, with $d(a, b)$ as the distance between two points,

$$
\begin{aligned}
\text{single} &= \min_{a \in A,\, b \in B} d(a, b) \\
\text{complete} &= \max_{a \in A,\, b \in B} d(a, b) \\
\text{average} &= \frac{1}{|A| \, |B|} \sum_{a \in A} \sum_{b \in B} d(a, b)
\end{aligned}
$$

where $|A|$ is the number of points in $A$.

The choice can change the answer. Picture six towns along a straight road, at kilometers 0, 2, 4.2, 7, 12 and 13, and call them A to F. Under either rule, E and F merge first at 1 km, then A and B at 2 km. What happens to C depends on the linkage. Its nearest town in the A and B cluster is B, 2.2 km away, and that's the only distance single linkage looks at, so C joins them. Complete linkage measures all the way to A, which is 4.2 km. C is only 2.8 km from D, so those two pair up instead.

![Merge trees for six towns on one road](/images/machine-learning-basics/18i-dendrograms.png)

The figure shows the order of the merges as a tree, called a **dendrogram**, with one panel for each linkage. The height of each bar shows the distance at which two clusters merged, and a cut across the tree gives you a clustering. At three clusters, single linkage has A, B and C together and D on its own. Complete linkage has A with B and C with D. A tall gap between merges suggests a natural place to cut. Both trees have their tallest one just before the last merge, which leaves two clusters, A to D and E with F.

Single linkage can follow long, winding shapes, but it also tends to chain. A few stray points between two groups act as stepping stones, and the groups get joined. Complete linkage gives tighter clusters and can cut up a long one. Another popular rule, **Ward linkage**, merges whichever pair raises the K-means total $J$ the least.

All of this gets expensive on big tables. The standard approach uses the distance between every pair of points, and 100,000 rows have about 5 billion pairs. That's 40 gigabytes at 8 bytes each. Early merges are never undone either, so one poor merge near the bottom affects everything above it.

## DBSCAN

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#dbscan" data-from="Groups in real data don&#x27;t have to be round." data-to="an end off each crescent">When would you choose DBSCAN over K-means?</p>
</aside>

Groups in real data don't have to be round. Stores follow roads, for instance, and earthquakes follow fault lines. The average position of points along a curve may not be near any of them. There are also points that belong to no group at all, and the methods so far put them in a cluster anyway unless you add a step to weed them out.

![Two crescents and twelve scattered points](/images/machine-learning-basics/18i-two-crescents.png)

In the left panel, K-means with two clusters puts 76 of the 300 crescent points on the wrong side. The border between two centers is always a straight line, and no straight line separates these shapes, so it cuts an end off each crescent.

**DBSCAN** treats a cluster as a crowded region with emptier space around it, whatever shape the region has. It needs two settings, a radius and a minimum number of points. A point with at least that many points within the radius, counting itself, is a **core point**. From there the clusters grow on their own. Start at any core point and add everything within its radius. If some of those are core points, add everything within their radius too, and keep going until nothing new turns up. Then start again from a core point that hasn't been used.

A point that gets picked up this way without being a core point sits at the edge of the cluster, and growth stops there. Whatever is never picked up is called **noise** and gets no cluster. With a radius of 0.2 and a minimum of 5 points, DBSCAN recovers both crescents exactly and leaves out all 12 stray points we scattered around them. We didn't have to tell it there were two clusters.

We did have to choose the radius, and the result is very sensitive to it.

| Radius | Clusters found | Points called noise |
| --- | --- | --- |
| 0.1 | 8 | 28 |
| 0.2 | 2 | 12 |
| 0.3 | 1 | 12 |

At 0.1 the crescents break into pieces, and at 0.3 they run together. It gets worse when one group is dense and another is sparse, because no single radius suits both. DBSCAN also struggles with many features. As features are added, the distances between points become more and more alike, and then it's hard to find a radius that separates crowded from empty.

That was the last of the four methods. Here is how they differ.

| Method | What a group is | What you choose | Where it struggles |
| --- | --- | --- | --- |
| K-means | Points that share a nearest center | The number of clusters | Long shapes and outliers |
| Gaussian mixture | Points that fit the same bell curve | The number of curves | Many features and few rows |
| Hierarchical | Points that merged below the cut | The linkage and where to cut | Large tables |
| DBSCAN | A crowded region | A radius and a minimum number of points | Groups of very different density |

## Cluster evaluation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/machine-learning-basics/clustering/#cluster-evaluation" data-from="If the groups are real, a slightly different sample" data-to="clearly better than those.">How can you tell whether the clusters you found are real?</p>
</aside>

Most clustering methods will give you groups whether or not there are any. K-means returns as many as you ask for, whatever the data looks like. DBSCAN can call everything noise, but with a large enough radius it will find a cluster in almost anything. So we need some reason to take the groups seriously.

One check is **stability**. If the groups are real, a slightly different sample of customers should lead to roughly the same ones. We took two random subsets with 80% of the customers in each, ran K-means on both, and used each set of centers to label all 120. Cluster numbers are arbitrary, so you can't compare the labels directly. Instead, look at pairs of customers and ask whether the two runs agree on putting them together or apart. The **adjusted Rand index** turns this into a score. It is 1 for a perfect match and about 0 for the amount of agreement you'd get by luck. Over 100 repeats, four clusters averaged 1.00. With three it was only 0.61, since the runs kept disagreeing about which groups to lump together. Five still scored 0.91, though, even with a real group cut in two.

Stability can even look good when there are no groups at all. We gave K-means 120 points scattered at random over a square and asked for four clusters. The scores are averages over 20 such datasets.

| Data, four clusters | Silhouette | Stability |
| --- | --- | --- |
| Customers | 0.70 | 1.00 |
| Randomly scattered points | 0.41 | 0.84 |

A stability of 0.84 would look respectable in a report. K-means tends to cut a square into quarters, and it does so in much the same way every time, even though nothing was there to find. That's why it helps to run your whole procedure on structureless data of the same size. Your real scores should be clearly better than those. Ours are, which isn't surprising for data we built out of four groups.

Plots help too, as does trying a second method. If K-means and hierarchical clustering mostly agree, the groups probably don't come from the quirks of one algorithm.

After all that, you still have to ask whether the clusters are useful. Look at a few members of each and see whether you can describe the group in a sentence. Check whether the groups differ on something you left out of the features, such as how many customers came back the next year. If the store would treat all four groups the same way, then finding them hasn't changed anything, however good the silhouette is. And a name like "loyal customers" is your interpretation. All the method saw was two columns of numbers.

## Key takeaways

- Clustering finds groups in unlabeled data. The features and their scaling largely decide what counts as similar.
- K-means alternates between assigning points to the nearest center and moving each center to the mean of its points. It's fast and works best on round groups of similar spread.
- A bad start can leave K-means stuck, so spread out the first centers and keep the best of several runs.
- The elbow and the silhouette can suggest a number of clusters, but what you plan to do with the groups should count too.
- Gaussian mixtures give each point a share in every cluster and let clusters differ in width. Hierarchical clustering records every merge, so you can choose the level of detail afterward.
- DBSCAN grows clusters through crowded regions. It handles odd shapes and stray points well, as long as one radius fits all the data.
- K-means will find clusters even in data that has none, and most other methods can too. Compare your scores with what the same method gets on structureless data before you believe them.

Our customers had only two features, so we could plot them and see the groups for ourselves. Most tables have far more columns than that. To look at those, we first have to squeeze the columns down to a few.
