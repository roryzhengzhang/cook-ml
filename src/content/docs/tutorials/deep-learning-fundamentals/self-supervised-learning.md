---
title: "Self-Supervised Learning"
description: "Learning features without labels: predicting hidden parts, contrastive learning, avoiding collapse, masked autoencoders and CLIP."
sidebar:
  order: 14
  label: "Self-Supervised Learning"
lastUpdated: 2026-12-31
---

Labels are the bottleneck of supervised learning. Somebody has to look at each example, and for medical images that somebody is a busy specialist. Meanwhile unlabeled data is everywhere. The web holds billions of images and more text than anyone could read.

Self-supervised learning makes up a task for which the data supplies its own answers. Hide part of an example and ask the network to fill it in, or ask whether two pictures came from the same photo. Nobody cares about the made-up task itself. The point is that solving it requires an understanding of the data, and the features learned on the way can be reused. Nearly all large language models are pretrained like this.

## Making labels from data

The made-up task is called a **pretext task**, and choosing it well takes some thought. It has to be hard enough that shortcuts won't solve it, and it has to reward the kind of knowledge you want.

Early attempts on images were inventive. Networks were asked to color grey photos, to arrange shuffled pieces of a picture, or to say by how much an image had been rotated. To notice that a dog is upside down, you have to know which way up dogs go.

Networks are also good at cheating. In the puzzle task, they learned to match tiny color distortions from the camera lens, which revealed where each piece came from without any idea of the content. Researchers had to remove that clue by hand. It's a pattern to watch for whenever you design a task, since the network will take the easiest way to a low loss.

Text turned out to be the friendliest case. Predicting the next word needs grammar, facts and some reasoning, and every sentence ever written is a training example. [Language modeling](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/) covers that path in full.

## Contrastive learning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/self-supervised-learning/#contrastive-learning" data-from="Two random changes of the same photo" data-to="different photos should stay apart.">Where does contrastive learning get its positive and negative pairs?</p>
</aside>

For images, one idea worked much better than the puzzles. We may not know what's in a photo, but we do know that a cropped copy of it shows the same thing.

**Contrastive learning** turns this into a task. Two random changes of the same photo, called **views**, should get similar vectors, and views of different photos should stay apart. The views come from [augmentation](/tutorials/deep-learning-fundamentals/regularization/#data-augmentation), with random crops, color changes and blur.

Write $z_i$ and $z_j$ for the vectors of two views of the same image, and $\text{sim}$ for the cosine similarity, which is 1 when two vectors point the same way. The usual loss is called **InfoNCE**:

$$
L = -\ln \frac{\exp(\text{sim}(z_i, z_j)/\tau)}{\sum_{k \neq i} \exp(\text{sim}(z_i, z_k)/\tau)}
$$

This is just cross entropy. The network has to pick the matching view out of all the other images in the batch. The **temperature** $\tau$ sets how strict the choice is. Suppose the right partner has a similarity of 0.9 and three others have 0.5, 0.1 and −0.2. With $\tau = 1$ the right one gets a probability of only 0.41, and the loss is 0.90. With $\tau = 0.2$ it gets 0.86 and the loss falls to 0.15. Low temperatures concentrate the effort on the few most similar wrong images.

```python
import torch
import torch.nn.functional as F

def info_nce(a, b, tau=0.2):
    """Row i of a and row i of b are two views of image i."""
    z = F.normalize(torch.cat([a, b]), dim=1)
    sim = z @ z.T / tau
    sim.fill_diagonal_(float('-inf'))          # never compare a view with itself
    n = len(a)
    partner = torch.cat([torch.arange(n) + n, torch.arange(n)])
    return F.cross_entropy(sim, partner)

torch.manual_seed(0)
a = torch.randn(64, 32)
print(info_nce(a, a + 0.1 * torch.randn(64, 32)).item() < info_nce(a, torch.randn(64, 32)).item())   # True
```

[SimCLR](https://arxiv.org/abs/2002.05709) showed how well this can work and what it needs. The choice of augmentations matters enormously, with crops and color changes together far ahead of anything else. Without color changes, the network can match two crops by their colors alone. Large batches help, because they supply more wrong answers to reject. And it pays to add a small extra network before the loss and throw it away afterwards, keeping the features from just before it.

## Few labels

The test of a self-supervised model is how much it helps when labels are scarce. We pretrained a small convolutional network on 1,200 digits without their labels, then fitted a linear classifier on its frozen features using only a few labeled digits per class.

![Accuracy with few labels](/images/deep-learning-fundamentals/20n-accuracy-by-label-count.png)

| Labels per digit | 1 | 5 | 50 |
| --- | --- | --- | --- |
| Raw pixels, linear classifier | 62% | 84% | 96% |
| Untrained network, linear classifier | 64% | 83% | 96% |
| Network trained on the labels only | 71% | 90% | 97% |
| Contrastive features, linear classifier | 79% | 92% | 98% |

With a single labeled example of each digit, contrastive features reach 79%. Training a network on the ten labels alone, with the same augmentation, gives 71%. As labels are added the methods converge, and at 50 per digit there's little left to gain.

The untrained network is a useful check. It has the same architecture with random weights and does no better than raw pixels, so the improvement does come from the pretraining. In this test the unlabeled images came from the same source as the labeled ones. That's the ideal situation, and you shouldn't expect as much when the two differ.

## Collapse

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/self-supervised-learning/#collapse" data-from="there's a perfect and useless answer" data-to="nothing has been learned.">What is the trivial solution when a method only pulls matching views together?</p>
</aside>

Comparing against thousands of other images is expensive, and some of those "others" actually show the same kind of thing. It would be simpler to only pull matching views together. But then there's a perfect and useless answer, which is to map every image to the same vector. All pairs agree perfectly and nothing has been learned. This is called **collapse**.

Several methods get away without negative examples by blocking that answer in other ways. [BYOL](https://arxiv.org/abs/2006.07733) uses two copies of the network. One is trained to predict the output of the other, and the second is a slowly moving average of the first that receives no gradient. Why this doesn't collapse isn't fully understood. Removing the extra prediction layer or the block on gradients makes it fail. [DINO](https://arxiv.org/abs/2104.14294) has a similar structure and keeps the outputs spread out by centering and sharpening them. Trained with vision transformers, its attention maps outline objects that nobody ever pointed out to it.

Others add a term to the loss that asks each feature to vary across the batch and to carry information the other features don't.

If you train such a model, track the spread of its outputs across a batch. When it heads to zero while the loss looks great, the model has collapsed.

## Masked prediction

Filling in blanks worked for text, and the same approach now works for images. It needs neither pairs nor carefully chosen augmentations.

[BERT](https://arxiv.org/abs/1810.04805) hides about 15% of the words in a text and predicts them from both sides. For images, the [masked autoencoder](https://arxiv.org/abs/2111.06377), or MAE, hides 75% of the patches and reconstructs their pixels. The difference in those numbers says something about the data. Neighboring pixels are so alike that with only 15% hidden, you could fill the gaps by copying from next door. Hiding most of the image forces the network to work out what's there.

MAE's encoder only processes the visible quarter of the patches, which makes training fast. Its features do very well after fine-tuning. With a linear classifier on frozen features, contrastive methods and DINO tend to be ahead. So the best choice depends on how you plan to use the model.

## Images and text

Captions are a cheap kind of label. Hundreds of millions of images on the web already come with some text, written by people who weren't thinking about machine learning at all.

[CLIP](https://arxiv.org/abs/2103.00020) trains an image encoder and a text encoder together with a contrastive loss on 400 million pairs. In a batch, each image has to find its own caption among all the others, and each caption its image. Afterwards both kinds of data live in one space.

This allows classification without any training on the classes. Write a sentence for each one, such as "a photo of a cat" and "a photo of a dog", embed them all, and see which is closest to the image. That's known as **zero-shot** classification. On ImageNet, the largest CLIP model matched a ResNet-50 that had been trained on all 1.28 million labels. It does less well on fine distinctions, on counting, and on subjects that web captions rarely describe. It also picks up the biases of its source.

The same embeddings are used for image search, and they guide [image generators](/tutorials/deep-learning-fundamentals/diffusion-models/#guidance) toward a text prompt.

## Choosing an approach

Pretraining your own model is worth considering when you have plenty of unlabeled data of a kind that public models haven't seen, such as scans from a particular instrument. Otherwise start from a published one. Fitting a linear classifier to its features takes an afternoon and will often be enough.

If you do pretrain, think first about what the views or masks teach. Asking for the same vector under color changes produces features that ignore color, which is unfortunate if you're trying to tell ripe fruit from unripe.

## Key takeaways

- Self-supervised learning builds a task from the data itself and keeps the features that solving it requires.
- Contrastive methods pull two views of an image together and push other images away. The augmentations decide what the features ignore.
- Methods without negative examples need some safeguard against collapse.
- Masked prediction hides a small share of words in text and most of the patches in images.
- CLIP puts images and text in one space, which allows classification from descriptions.
- In our digit test, pretraining without labels raised accuracy with one label per class from 71% to 79%. The gain shrank as labels were added.

Filling in missing parts is close to creating something new. The next three chapters are about networks that generate data.
