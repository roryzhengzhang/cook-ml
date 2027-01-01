---
title: "Graph Neural Networks"
description: "Learning on connected data: message passing, graph convolutions, attention, oversmoothing, expressive power and large graphs."
sidebar:
  order: 12
  label: "Graph Networks"
lastUpdated: 2026-12-31
---

A lot of data is about connections. Atoms are joined by bonds, people by friendships, papers by citations, and intersections by roads. The connections often say more than the items themselves. If most of your friends like climbing, that's a better hint about you than your age.

Images and sentences fit neatly into grids and lines, and convolution and recurrence rely on that. A graph has no such layout. One node has two neighbors and another has two thousand, and there's no first neighbor or last one. Graph neural networks carry the idea of looking at the neighborhood over to this setting.

## Graphs as input

It isn't obvious how to feed a graph to a network, and the obvious try shows what has to be avoided.

A graph consists of **nodes** and **edges**. Each node usually has some features, such as an atom's element or a user's profile, and edges can have features too. You could write the connections as a table with a 1 wherever two nodes are linked, called the **adjacency matrix** $A$, and give it to an ordinary network. But the order of the rows is arbitrary. Number the nodes differently and the same graph turns into a completely different table. A graph with one more node wouldn't even fit.

What we need is a layer that gives the same answer whatever the numbering and works for any number of nodes. When nodes are relabeled, per-node outputs should be relabeled along with them, and a prediction for the entire graph shouldn't change at all.

## Message passing

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/graph-neural-networks/#message-passing" data-from="The combining step has to ignore the order" data-to="all qualify.">Which ways of combining neighbor messages are allowed?</p>
</aside>

The solution is to have every node do the same simple thing, which is to collect information from its neighbors and update itself.

One layer of **message passing** has three steps. Each node sends a message computed from its features. Each node combines the messages that arrive. Then it updates its own features using the result. The combining step has to ignore the order of the neighbors, and sums, averages and maximums all qualify.

Here's a round in its barest form. Every node takes the average of itself and its neighbors, with no weights involved.

![One round of averaging](/images/deep-learning-fundamentals/20l-one-round-of-averaging.png)

Node C starts at 6 and is linked to A, B and D. Its new value is $(6 + 1 + 2 + 0)/4 = 2.25$. Node E only has D for a neighbor and gets $(4 + 0)/2 = 2$.

After one round, a node knows about its direct neighbors. After two, it has heard from the neighbors of its neighbors, since they passed on what they collected. In this way $k$ layers let information travel $k$ steps, just as stacked convolutions widen the [receptive field](/tutorials/deep-learning-fundamentals/convolutional-networks/#receptive-fields).

## Graph convolutions

To make this learnable, we add a weight matrix and an activation. The **graph convolutional network**, or [GCN](https://arxiv.org/abs/1609.02907), computes

$$
H' = \phi\!\left( D^{-1/2} (A + I) D^{-1/2} H W \right)
$$

$H$ has a row of features for every node. Adding the identity $I$ to the adjacency matrix gives every node an edge to itself, so that it keeps its own information. $D$ is a diagonal matrix with the number of edges at each node, counting that extra one. Scaling by it on both sides works like the average above and keeps nodes with thousands of neighbors from producing huge sums.

The weights $W$ are shared by all nodes, so their number doesn't depend on the size of the graph. In code, a layer takes a few lines.

```python
import torch

def gcn_layer(H, A, W):
    A = A + torch.eye(len(A))
    d = A.sum(1) ** -0.5
    return torch.relu((d[:, None] * A * d) @ H @ W)

torch.manual_seed(0)
A = torch.tensor([[0, 1, 1, 0, 0], [1, 0, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 0, 1], [0, 0, 0, 1, 0]]).float()
H, W = torch.randn(5, 4), torch.randn(4, 3)
new_order = torch.tensor([3, 0, 4, 2, 1])

before = gcn_layer(H, A, W)[new_order]
after = gcn_layer(H[new_order], A[new_order][:, new_order], W)
print(torch.allclose(before, after, atol=1e-6))   # True
```

The test at the end renumbers the nodes and confirms that the outputs are renumbered in the same way.

In a GCN, a neighbor's influence is fixed by the number of edges. The [graph attention network](https://arxiv.org/abs/1710.10903) learns it, scoring each neighbor and applying softmax over the neighborhood. Seen this way, a transformer is a graph attention network on a graph where every word is connected to every other.

## Tasks on graphs

The layers turn each node's features into something informed by its surroundings. What you attach at the end depends on the question.

- **Node prediction** puts a classifier on each node, for example to flag fraudulent accounts.
- **Edge prediction** scores a pair of nodes, often with the dot product of their vectors. Friend suggestions and recommendations work this way.
- **Graph prediction** first pools all nodes into one vector with a sum or an average. That's how you'd predict whether a molecule dissolves in water.

Node prediction has an unusual feature. There's often a single graph, and only some of its nodes have labels. The unlabeled ones still take part in the message passing, so they help even though they add nothing to the loss. It also makes evaluation tricky. If test nodes are linked to training nodes, as they usually are, information moves between the two groups. Whether that's fair depends on whether the links would exist at the time of prediction. For data that grows over time, split by date.

## Oversmoothing

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/graph-neural-networks/#oversmoothing" data-from="Averaging makes neighbors more alike" data-to="nothing is left to tell them apart.">What happens to node features after many rounds of averaging?</p>
</aside>

Deeper networks have been better in most of this tutorial. On graphs, a plain stack starts to fail after a handful of layers.

Averaging makes neighbors more alike. In the five-node example, after 30 rounds every node holds 2.73, and nothing is left to tell them apart. Repeated averaging over a connected graph always makes the values approach the same value or a simple pattern set by the number of edges. This is called **oversmoothing**.

We tested it on artificial graphs with 600 nodes in three groups. Nodes have 7.5 neighbors on average, and 79% of the edges stay within a group. Each node has features that hint weakly at its group, and only 60 nodes are labeled.

![Accuracy by number of layers](/images/deep-learning-fundamentals/20l-depth-and-oversmoothing.png)

A network that ignores the edges gets 58% right, where guessing would give 33%. A GCN with four layers reaches 96%, so the connections carry most of the information here. With eight layers, the plain GCN drops to guessing, and all its node vectors point in the same direction. Residual connections bring the 16-layer network back to 96%.

Not all of the collapse is due to averaging. The network without edges also fails at 16 layers, since [plain deep stacks](/tutorials/deep-learning-fundamentals/initialization-and-normalization/#residual-connections) are hard to train in general. The GCN just gets there sooner. The residuals didn't make depth useful either, as four layers were already enough. Most graph networks in practice have two to five.

## What message passing can't see

Since nodes only hear summaries of their neighborhoods, some differences are invisible to them. Compare a ring of six nodes with two separate triangles, where all nodes have the same features. In both, every node has two neighbors that look like itself. Each round gives all of them the same result, so no message-passing network of this kind can tell the two apart. For a chemist that would matter, since ring sizes change a molecule's behavior.

The choice of combining step makes a difference too. An average can't distinguish two identical neighbors from twenty. A sum can, and [Xu and colleagues](https://arxiv.org/abs/1810.00826) showed that sums give the most power possible within this family. Extra features such as node degrees, ring counts or random walk statistics are a common way to go beyond it.

Edges that connect unlike things also cause trouble. In a dating network, or a graph of fraudsters linked to their victims, a node's neighbors are typically of the other kind, and averaging blurs exactly what you want to know. Keeping a node's own features separate from the neighborhood summary helps. So does checking how a model that ignores the edges performs.

## Large graphs

A social network with a billion nodes doesn't fit on a GPU, and you can't just take a random batch of nodes, because each one needs its neighbors, and those need theirs. With 100 neighbors per node, two layers already involve 10,000 nodes for a single prediction.

[GraphSAGE](https://arxiv.org/abs/1706.02216) samples a fixed number of neighbors at each layer, such as 15 and then 10, which limits the work to about 165 sampled nodes per prediction. Other methods split the graph into clusters and train on one at a time. A third option is to do the averaging once in advance, store the results as features, and train an ordinary network on them. That's simple and often surprisingly competitive.

## Key takeaways

- Graphs have no fixed size or order, so a layer must give consistent results however the nodes are numbered.
- In message passing, each node combines messages from its neighbors with an operation that ignores order, then updates itself.
- $k$ layers spread information $k$ steps. Most graph networks use only a few.
- Repeated averaging makes nodes indistinguishable. Residual connections prevented the collapse in our test.
- Some structures look identical to message passing, and averages lose the number of neighbors.
- Always compare with a model that ignores the edges, and watch for leaks between linked training and test nodes.

Every architecture so far has needed labeled examples for its own task. The next two chapters look at how to get by with far fewer of them.
