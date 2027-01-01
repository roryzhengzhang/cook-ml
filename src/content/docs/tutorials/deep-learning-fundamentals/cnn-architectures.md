---
title: "CNN Architectures"
description: "What a decade of image networks taught, from LeNet and VGG to ResNet, MobileNet, EfficientNet and ConvNeXt."
sidebar:
  order: 8
  label: "CNN Architectures"
lastUpdated: 2026-12-31
---

Knowing what a convolution does leaves a great many choices open. How many layers should there be, how wide, and with what filter sizes? Theory has little to say about any of it. The answers came from years of competition on shared benchmarks, above all ImageNet, where a network has to sort photos into 1,000 categories.

You'll rarely need to design such a network yourself, since good ones can be downloaded. Their history is still worth knowing, because each one isolated an idea that's now used everywhere. Small filters, bottlenecks, shortcuts and depthwise convolutions all turn up well beyond image classification.

## The basic layout

One pattern has survived from the very beginning. [LeNet](https://doi.org/10.1109/5.726791) read handwritten digits in the 1990s with alternating convolutions and pooling, followed by fully connected layers. Resolution goes down through the network while the number of channels goes up.

[AlexNet](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) made the same layout bigger in 2012, with ReLU units, dropout, heavy augmentation and two GPUs. Its top-5 error on ImageNet was 15.3%, against 26.2% for the runner-up. Top-5 means that the right label was among the five best guesses. That result convinced much of the field to switch to deep learning.

Modern networks are usually described in three parts. A **stem** shrinks the image right away. The **body** has several stages of repeated blocks, each at half the resolution of the one before. A **head** turns the final features into an answer.

## Repeated blocks

AlexNet's layers were all different and chosen by hand, which made it hard to know what to change. [VGG](https://arxiv.org/abs/1409.1556) asked how far you could get with a single recipe. It uses only 3 × 3 convolutions, in groups of two to four, with pooling after each group. Going from 11 to 19 layers improved accuracy, and that made a strong case for depth and for [stacking small filters](/tutorials/deep-learning-fundamentals/convolutional-networks/#receptive-fields).

VGG is also expensive. VGG-16 has 138 million parameters and needs 15 billion multiply-adds per image. Its plain structure still makes it a popular feature extractor for things like style transfer.

![Four kinds of blocks](/images/deep-learning-fundamentals/20h-network-blocks.png)

## Bottlenecks and branches

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/cnn-architectures/#bottlenecks-and-branches" data-from="first cuts the channels" data-to="about 17 times fewer.">How does a bottleneck block save parameters?</p>
</aside>

The cost of a 3 × 3 layer grows with the product of its input and output channels, so wide layers get expensive quickly. The cure is to do the spatial work on fewer channels.

A **bottleneck** first cuts the channels with a 1 × 1 convolution, runs the 3 × 3 layer on the smaller set, and expands again. For 256 channels squeezed to 64, that takes 69,632 weights. Two plain 3 × 3 layers at the full width take 1,179,648, so the bottleneck needs about 17 times fewer.

[GoogLeNet](https://arxiv.org/abs/1409.4842) combined this with parallel branches. Each block runs 1 × 1, 3 × 3 and 5 × 5 filters side by side and joins the results, so the network needn't commit to one scale. With under 7 million parameters it came within two points of VGG-16. The branching design has faded, since it has many settings to tune. Bottlenecks stayed.

## Shortcuts

By 2015 the obvious next step was to go deeper, and it had stopped working. Plain networks with 30 or more layers had higher training error than those with 18. [Residual connections](/tutorials/deep-learning-fundamentals/initialization-and-normalization/#residual-connections) solved this, and [ResNet](https://arxiv.org/abs/1512.03385) used them to reach 152 layers.

Where the resolution drops and the channels double, the input and output of a block have different shapes and can't be added directly. ResNet puts a 1 × 1 convolution with stride 2 on those few shortcuts to make them match.

ResNet-50, with bottleneck blocks and 25.6 million parameters, became the default image network for years, and it's still the baseline that new ideas are measured against. [DenseNet](https://arxiv.org/abs/1608.06993) took the idea further and gives every layer the outputs of all earlier layers in its stage. It uses few parameters, but it has to keep a lot of maps in memory.

## Depthwise separable convolutions

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/cnn-architectures/#depthwise-separable-convolutions" data-from="An ordinary convolution does two jobs" data-to="mixes channels.">What two jobs does a depthwise separable convolution split apart?</p>
</aside>

Phones and cameras can't spend billions of operations on each frame. An ordinary convolution does two jobs at once. It looks for spatial patterns and it mixes channels. Splitting the jobs is much cheaper.

A **depthwise** convolution applies one 3 × 3 filter to each channel separately, with no mixing. A 1 × 1 convolution then combines the channels. Going from 128 to 256 channels takes 294,912 weights the ordinary way and 33,920 this way, which is nearly 9 times fewer.

[MobileNet](https://arxiv.org/abs/1704.04861) is built from these pairs. Its [second version](https://arxiv.org/abs/1801.04381) turns the bottleneck inside out. It expands the channels first, does the cheap depthwise step on the wide version, and then compresses again. MobileNetV2 slightly beats VGG-16 on ImageNet with 3.5 million parameters and a fiftieth of the computation.

Fewer operations don't always mean a faster network. Depthwise layers move a lot of memory for little arithmetic, and some hardware handles that badly. Measure the speed on the device you'll use.

## Scaling a network

Given a good small network and a bigger budget, you could add layers, add channels or feed in larger images. Any one of them alone gives shrinking returns. A larger image, for instance, needs more layers to cover it and more channels to describe the extra detail.

[EfficientNet](https://arxiv.org/abs/1905.11946) raises all three together. Each step multiplies depth by 1.2, width by 1.1 and image size by 1.15. Cost grows with depth and with the square of the other two, so one step costs $1.2 \times 1.1^2 \times 1.15^2 \approx 1.92$ times as much, or roughly double. The starting point was found by an automated search over architectures.

![Accuracy against cost](/images/deep-learning-fundamentals/20h-accuracy-and-cost.png)

The accuracies are for the original pretrained weights in the [torchvision library](https://docs.pytorch.org/vision/stable/models.html). The number after each name gives parameters in millions, and the horizontal axis is stretched so that each step of the same length multiplies the cost. EfficientNet-B0 beats ResNet-50 with about a tenth of the computation. VGG-16 and AlexNet show that a large number of parameters guarantees very little.

## Training recipes

Comparisons like this hide something. The networks came out in different years and were trained in different ways, so the chart mixes the value of an architecture with the value of its training.

The effect is large. The same library offers a second set of weights for ResNet-50. The network is identical, and only the training changed, with a longer schedule, stronger augmentation, label smoothing and an average of the weights. Accuracy goes from 76.1% to 80.9%. That's a bigger jump than the one from ResNet-50 to ResNet-152 under the old recipe, which gave 78.3%.

So when a paper reports a new architecture that wins by two points, check whether the baseline got the same training. Often it didn't.

## ConvNets after transformers

[Vision transformers](/tutorials/deep-learning-fundamentals/attention-and-transformers/#vision-transformers) overtook convolutional networks on large benchmarks around 2021, and it wasn't clear whether attention itself deserved the credit. [ConvNeXt](https://arxiv.org/abs/2201.03545) tested this by changing a ResNet one step at a time to look more like a transformer. It uses 7 × 7 depthwise filters, layer norm, fewer activations and a modern recipe. The result has no attention at all and keeps up with transformers of similar size.

Much of the gap therefore came from design details and training. Convolutional networks remain a good choice with moderate amounts of data, for high-resolution images and on small devices. Transformers pull ahead with very large datasets, and they make it easier to combine images with text.

## Choosing a network

Take a pretrained network and [fine-tune it](/tutorials/deep-learning-fundamentals/transfer-learning/) unless you have a specific reason not to. ResNet-50 and ConvNeXt-T are safe starting points, MobileNet suits phones, and EfficientNet is worth a look when arithmetic is the limit. Begin with a small version. It gives faster experiments, and trying a larger one later is a one-line change.

## Key takeaways

- Most image networks share a layout in which resolution falls and channels grow from stage to stage.
- VGG showed the value of depth with small filters, and ResNet's shortcuts made real depth trainable.
- Bottlenecks and depthwise separable convolutions do the spatial work on fewer channels or one channel at a time, which cuts the cost by a large factor.
- Depth, width and image size work best when they grow together.
- Training recipes can matter as much as architecture. ResNet-50 gained almost five points with no change to the network.

All of these networks answer a single question about the whole image. Many applications also need to know where things are, and sometimes which pixels belong to them.
