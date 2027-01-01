---
title: "Convolutional Networks"
description: "How convolutional layers work in detail: channels, padding, stride, receptive fields, pooling and what happens when the input shifts."
sidebar:
  order: 7
  label: "Convolutions"
lastUpdated: 2026-12-31
---

A modest photo of 224 by 224 pixels in color has about 150,000 numbers in it. Connect each of them to a thousand hidden units and the first layer alone needs 150 million weights. Worse, the network would have to learn what an edge looks like separately for every place an edge could be.

Images come with structure that makes most of those weights unnecessary. Nearby pixels belong together, and a pattern means the same thing wherever it shows up. Convolutional layers build both facts in. [Machine Learning Fundamentals](/tutorials/machine-learning-basics/neural-networks/#convolutional-networks) introduced a single filter sliding over a digit. This chapter covers what you need to read and design real convolutional networks, including how shapes change from layer to layer and how much of the image each unit can see.

## Two assumptions

It's worth being precise about what convolution assumes, because the same assumptions tell you where it won't work.

The first is **locality**. A unit looks only at a small patch of the input. This is reasonable if the first useful features, such as edges and corners, can be recognized from a few neighboring pixels. The second is **weight sharing**. The same filter is used at every position, which makes sense if a pattern is equally meaningful anywhere.

Together they shrink a layer enormously. A 3 × 3 filter on a color image has 27 weights and an intercept, whether the image has a thousand pixels or ten million.

Sound has this structure along the time axis, and so do many sensor signals. A spreadsheet doesn't. Its columns have no natural order, and neighbors in the table aren't related. On the other hand, in tasks such as aligned face recognition the mouth is always near the bottom, and sharing one filter everywhere throws that information away.

## Channels

One filter finds one kind of pattern, and a useful layer needs many. So a convolutional layer has a whole set of filters, and each produces its own map. These maps are the **channels** of the output.

A filter always spans all channels of its input. For a color image it's really a small block of 3 × 3 × 3 weights. It multiplies the block with the patch underneath, adds everything up and writes one number. With $C_{\text{in}}$ input channels, $C_{\text{out}}$ filters and a $k \times k$ window, the layer has

$$
C_{\text{out}} \left( k^2\, C_{\text{in}} + 1 \right)
$$

parameters. Going from 64 to 128 channels with 3 × 3 filters takes 73,856. The size of the image appears nowhere in this formula. It does determine the amount of computing, since those filters have to be applied at every position.

Here's the operation written out with loops, compared with the library version.

```python
import torch
from torch import nn

def conv(x, weight, bias):
    C, H, W = x.shape
    out_channels, _, k, _ = weight.shape
    out = torch.zeros(out_channels, H - k + 1, W - k + 1)
    for c in range(out_channels):
        for i in range(H - k + 1):
            for j in range(W - k + 1):
                out[c, i, j] = (x[:, i:i + k, j:j + k] * weight[c]).sum() + bias[c]
    return out

torch.manual_seed(0)
x = torch.randn(3, 8, 8)
layer = nn.Conv2d(3, 5, kernel_size=3)
print(torch.allclose(conv(x, layer.weight, layer.bias), layer(x[None])[0], atol=1e-5))   # True
```

Mathematicians would call this cross-correlation, since a true convolution flips the filter first. The filters are learned, so the flip makes no difference.

## Padding and stride

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/convolutional-networks/#padding-and-stride" data-from="A filter can't be centered on the outermost pixels" data-to="one pixel on each side.">Why does an unpadded 3 × 3 convolution shrink the image?</p>
</aside>

Left alone, each convolution makes the image a little smaller, which limits how many you can stack. At other times you want the image to shrink, and quickly, to save work. Two settings control this.

A filter can't be centered on the outermost pixels, because part of it would hang over the edge. So a 3 × 3 filter without any help loses one pixel on each side. **Padding** adds a border, normally of zeros, to make room. **Stride** is how far the filter moves between positions. A stride of 2 visits every other position and halves the height and width.

![Filter positions with padding and stride](/images/deep-learning-fundamentals/20g-padding-and-stride.png)

For an input of size $n$, filter size $k$, padding $p$ and stride $s$, the output size is

$$
\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

where the brackets mean rounding down. With 224 pixels, a 7 × 7 filter, padding 3 and stride 2, that's 223/2 rounded down to 111, plus 1, so 112. Most networks keep the size fixed with 3 × 3 filters and padding 1, then halve it at a few chosen layers. They usually double the number of channels at the same time, trading resolution for variety.

## Receptive fields

To recognize a face, a unit has to see a face-sized area. Since a single small filter sees very little, it matters how quickly the view grows as layers are stacked.

The **receptive field** of a unit is the part of the input that can affect it. One 3 × 3 layer gives a field 3 pixels wide. In the next layer, each unit sees 3 of those, which overlap, so the field is 5 wide. A third layer makes it 7.

![Receptive fields, possible and actual](/images/deep-learning-fundamentals/20g-receptive-fields.png)

This explains why networks use small filters. Three 3 × 3 layers cover the same 7 × 7 area as a single 7 × 7 layer. With equal channel counts they need 27 weights for every 49, and they get two extra nonlinearities in between.

Growing by 2 pixels per layer is still slow. Ten layers only reach 21. Strides speed it up, because after halving the resolution, every step in the smaller map covers two pixels of the original. Three rounds of two convolutions and a stride-2 pool reach 36. **Dilated** filters leave gaps between the pixels they read. With gaps of 1, 2, 4 and 8, four layers see 31 pixels without losing any resolution, which helps when you need a prediction for every pixel.

The right side of the figure shows a catch. We measured how strongly each input pixel affects one output in untrained networks with ten layers. In theory the field is 21 × 21. But about 84% of the influence, measured by squared gradients, comes from the central 9 × 9 area, which is less than a fifth of it. Pixels near the center reach the output along many more paths than those at the edge. [Luo and colleagues](https://arxiv.org/abs/1701.04128) called this the effective receptive field. Training can widen it, but it's a good reason to design for more coverage than the formula says you need.

## One by one convolutions

A 1 × 1 filter sounds useless, since it sees a single pixel. Its value is in the channels. At each position it reads all of them and produces a new mixture, so it works like a small fully connected layer applied at every pixel separately.

It's mainly used to change the number of channels cheaply. Cutting 256 channels to 64 before an expensive 3 × 3 layer and expanding back afterwards can save most of the cost. Nearly every [modern architecture](/tutorials/deep-learning-fundamentals/cnn-architectures/) relies on this.

## Pooling

For classification, the exact position of a feature matters less than its presence. **Pooling** summarizes small windows by their maximum or average, which shrinks the map without adding parameters. Many newer networks leave it out and use strided convolutions, letting the network learn how to shrink.

One form has become standard. **Global average pooling** replaces each final feature map with its average, so that 512 maps become 512 numbers, however large the image was. Older networks flattened the maps and connected everything to a wide layer. In VGG-16, that one layer has 103 million weights out of 138 million. Averaging first and then predicting 1,000 classes takes 513,000. It also lets the same network accept images of different sizes.

## Shifted inputs

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/convolutional-networks/#shifted-inputs" data-from="a shift of two pixels in the input" data-to="not match any whole step.">Is a network with stride 2 truly indifferent to small shifts?</p>
</aside>

People often say that convolutional networks don't care where an object is. That's only partly true, and the details can bite.

Convolution is **equivariant** to shifts, which means that moving the input moves the output by the same amount. Nothing is lost, and the map simply slides along. What a classifier needs is **invariance**, where the output doesn't change at all. Global pooling gets you close to that by throwing positions away.

Stride breaks the pattern. With a stride of 2, a shift of two pixels in the input becomes a shift of one in the output. A shift of one pixel would have to become half a step, and it does not match any whole step. The filters then land on different pixels and the values change. In a small random network with one convolution and one pooling layer, moving digits by two pixels shifted the output exactly. Moving them by a single pixel changed it by 39% of its usual variation.

As a result, a real classifier's confidence can jump when an image moves by one pixel. Blurring slightly before each stride [reduces the problem](https://arxiv.org/abs/1904.11486), and random crops during training help too. Rotations and changes of scale aren't built in at all. The network has to learn them from examples.

## Key takeaways

- Convolution assumes that useful patterns are local and mean the same thing everywhere. Data without that structure doesn't benefit.
- Each filter spans all input channels and makes one output channel. The parameter count doesn't depend on the image size.
- Output size is $\lfloor (n + 2p - k)/s \rfloor + 1$.
- Stacks of small filters reach a large receptive field with fewer weights. The part that really matters is smaller than the formula suggests.
- 1 × 1 convolutions mix channels, and global average pooling replaces enormous final layers.
- Convolution follows shifts, but stride makes the match inexact.

These are the parts. How to arrange them into a network with good accuracy for its cost took about a decade of experiments, which the next chapter follows.
