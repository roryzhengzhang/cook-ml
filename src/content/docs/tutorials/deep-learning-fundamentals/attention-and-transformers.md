---
title: "Attention and Transformers"
description: "From attention as a soft lookup to the transformer block, encoders and decoders, vision transformers, and how attention compares with convolution and recurrence."
sidebar:
  order: 11
  label: "Transformers"
lastUpdated: 2026-12-31
---

Squeezing a long sentence into a single vector loses information, and no amount of training gets it back. People don't translate that way either. They keep the original in front of them and look at the part they need.

Attention gives a network the same ability. It was added to recurrent translation models in [2014](https://arxiv.org/abs/1409.0473), and three years later the [transformer](https://arxiv.org/abs/1706.03762) threw out the recurrence and kept only the attention. Since then it has become the common architecture for text, and a strong one for images, audio and proteins.

This chapter explains the mechanism and how it fits into deep learning as a whole. [Attention and Positional Information](/tutorials/llm-fundamentals/attention-and-positional-information/) and the chapter after it in LLM Fundamentals go much further into the versions used in language models.

## Attention as a lookup

What we want is a way to fetch information from a set of items when we don't know in advance which one will be needed. A dictionary in a program does something similar. You supply a key and get back the matching value. But an exact match either succeeds or fails, and there's no slope to learn from.

Attention is a soft version. Every item offers a **key** $k_i$ that describes it and a **value** $v_i$ that holds its content. You bring a **query** $q$. The dot product $q \cdot k_i$ scores how well each key matches, [softmax](/tutorials/machine-learning-basics/logistic-regression/#softmax-regression) turns the scores into weights that add up to 1, and the result is the weighted average of the values:

$$
\text{output} = \sum_i a_i v_i \qquad a_i = \text{softmax}_i\!\left(\frac{q \cdot k_i}{\sqrt{d}}\right)
$$

$d$ is the length of the query and key vectors. Dot products of long vectors tend to be large, which would push softmax to put everything on one item and leave almost no gradient. Dividing by $\sqrt{d}$ keeps them in range.

For example, take the query (1, 0) and three items with keys (1, 0), (0, 1) and (1, 1) and values 10, 20 and 30. The scores are 1, 0 and 1. After dividing by $\sqrt{2}$ and applying softmax, the weights are 0.40, 0.20 and 0.40. The output is 20, pulled equally toward 10 and 30.

Because everything here is smooth, the network can learn what to ask for, how items should describe themselves and what they should hand over.

## Fixing the bottleneck

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/attention-and-transformers/#fixing-the-bottleneck" data-from="the decoder builds a query from its own state" data-to="for every word it writes.">How does attention remove the need for one summary vector?</p>
</aside>

With attention, the encoder keeps its state for every input word, and the decoder builds a query from its own state to fetch what it needs, with a fresh set of weights for every word it writes.

To see what that changes, we trained two small encoder-decoder networks to reverse a string of symbols. Both had the same number of parameters. One could look back at the input through attention, and the other had only the final summary.

![Reversal with and without attention](/images/deep-learning-fundamentals/20k-attention-on-reversal.png)

With up to six symbols both are close to perfect. After that the summary vector fills up, and by 20 symbols the accuracy is down to 55%. The network with attention stays above 99%.

The right side shows the weights it learned. Nobody told it that the first output should come from the last input. Each row mostly picks out one symbol, and together they form the reversed order. Not every row is sharp, because the encoder's states already contain some information about their neighbors. Attention maps are often read as explanations of a model's answer. They show where information was read from, and that isn't always the same as why the model decided as it did.

## Self-attention

If attention can connect a decoder to an encoder, it can also connect a sequence to itself. In **self-attention**, every position sends out a query to all positions in the same sequence, itself included. Queries, keys and values all come from the same vectors $X$ through three learned matrices.

$$
Q = XW_Q \quad K = XW_K \quad V = XW_V \qquad \text{output} = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

Any two words are now one step apart, however far they're separated in the text. The path between "keys" and "are" no longer runs through every word in between, so the gradient doesn't fade with distance. And since no position waits for another, the whole sequence can be processed at once.

One set of weights can only follow one kind of relation at a time. **Multi-head attention** runs several smaller attentions in parallel, each with its own matrices, and joins the results. One head may link a verb to its subject while another looks at the previous word.

```python
import torch
from torch import nn

class SelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, causal=False):
        B, T, W = x.shape
        split = lambda t: t.view(B, T, self.heads, W // self.heads).transpose(1, 2)
        q, k, v = (split(t) for t in self.qkv(x).chunk(3, dim=-1))
        scores = q @ k.transpose(-2, -1) / (W // self.heads) ** 0.5
        if causal:
            hidden = torch.ones(T, T, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(hidden, float('-inf'))
        weights = scores.softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, W)), weights

torch.manual_seed(0)
x = torch.randn(2, 5, 32)
out, weights = SelfAttention(32, heads=4)(x, causal=True)
print(out.shape, weights.shape)          # torch.Size([2, 5, 32]) torch.Size([2, 4, 5, 5])
print(weights[0, 0, 1, 2:].sum().item())   # 0.0, position 1 can't see later ones
```

The causal option hides later positions. Language models need it, because a model that predicts the next word must not be able to read it.

## Position

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/attention-and-transformers/#position" data-from="Shuffle the input and the outputs" data-to="with no other change.">What does self-attention do with the order of its inputs?</p>
</aside>

Self-attention treats its input as a set. Shuffle the input and the outputs come out shuffled in the same way, with no other change. For language that's a disaster, since order carries meaning.

So the position has to be supplied. The simplest way is to add a vector for each position to the embeddings, either learned or built from sine waves of different lengths. Many current models instead rotate the queries and keys by an angle that depends on the position, which makes the scores depend on how far apart two words are. [Rotary position embedding](/tutorials/llm-fundamentals/attention-and-positional-information/#rotary-position-embedding) explains how that works.

## The transformer block

Attention only takes averages of values, which is a linear operation once the weights are fixed. Something else has to process what was gathered. A transformer block alternates the two.

![A transformer block](/images/deep-learning-fundamentals/20k-transformer-block.png)

Attention moves information between positions. The feed-forward network then works on each position alone, with two or three linear layers and a nonlinearity, usually expanding to about four times the width in the middle. It holds most of the parameters. Around both are the residual connections and [pre-norm](/tutorials/deep-learning-fundamentals/initialization-and-normalization/#ordering-the-block) from earlier in this tutorial, without which a deep stack wouldn't train.

The block returns exactly the shape it receives, so you can stack as many as you like. Small models have around 12, and large ones over 100.

## Encoders and decoders

The original transformer was built for translation and had both halves. Since then the field has split into three families, which differ mainly in what each position may look at.

| Family | What a position sees | Typical use | Example |
| --- | --- | --- | --- |
| Encoder | the whole input | classifying, search, tagging | [BERT](https://arxiv.org/abs/1810.04805) |
| Decoder | itself and earlier positions | generating text | GPT models |
| Encoder-decoder | the encoder sees everything, the decoder sees earlier outputs and the encoder's result | translation, speech to text | T5, Whisper |

In the last family the decoder reads the encoder through **cross-attention**, where the queries come from one sequence and the keys and values from another. Cross-attention is also how image generators listen to a text prompt.

Most large language models are decoders. Generating text turns out to be a general skill, since almost any task can be phrased as a continuation.

## Vision transformers

Nothing in the block is specific to words. The [Vision Transformer](https://arxiv.org/abs/2010.11929), or ViT, cuts an image into patches of 16 × 16 pixels and treats each one as a token. A 224 × 224 image gives 196 of them. Each patch has 768 numbers in it, which a linear layer turns into an embedding.

A convolutional network knows from the start that nearby pixels are related. ViT has to learn it. Trained on ImageNet alone with 1.3 million images, the original version did worse than a comparable ResNet. After pretraining on 300 million images it came out ahead. Stronger augmentation later narrowed the gap on smaller datasets. The pattern is a general one, since built-in assumptions help most when data is scarce.

## Choosing between architectures

Convolution, recurrence and attention differ in how they connect positions, and that decides what each is good at. For a sequence of length $n$:

| | Convolution | Recurrence | Self-attention |
| --- | --- | --- | --- |
| Work grows with | $n$ | $n$ | $n^2$ |
| Steps that must run in order | 1 per layer | $n$ | 1 per layer |
| Layers needed to connect distant positions | many | 1 | 1 |
| Built-in assumption | nearby inputs belong together | the past fits in a fixed state | almost none |

The square is what attention pays for connecting everything with everything. Twice the length means four times as many scores. For an image, going from 224 to 448 pixels makes 784 patches, and the score table grows 16-fold. Much recent work goes into making attention cheaper, and [Efficient Attention Mechanisms](/tutorials/llm-deep-dive/efficient-attention-mechanisms/) surveys it.

With limited data and a local structure, convolution is still a fine choice. For streaming input on a small device, think about recurrence. When you have a lot of data or a pretrained model, the transformer is the default.

## Key takeaways

- Attention compares a query with keys and returns a weighted average of values, so a network can learn where to look.
- It removes the fixed-size summary between encoder and decoder. In our reversal test, accuracy at 20 symbols went from 55% to over 99%.
- Self-attention links any two positions in one step and runs in parallel, at a cost that grows with the square of the length.
- It ignores order unless positions are supplied.
- A transformer block alternates attention, which moves information between positions, with a feed-forward network that works on each one alone.
- Transformers assume little about the data, so they need more of it or a pretrained start.

Sequences and images are two kinds of arrangement. Molecules, road maps and social networks follow neither, and the next chapter handles connections of any shape.
