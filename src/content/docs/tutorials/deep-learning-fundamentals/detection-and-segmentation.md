---
title: "Detection and Segmentation"
description: "Finding objects and labeling pixels: overlap scores, two-stage and one-stage detectors, non-maximum suppression, U-Net and mask prediction."
sidebar:
  order: 9
  label: "Detection and Segmentation"
lastUpdated: 2026-12-31
---

A single label per image is enough to sort holiday photos. It doesn't help a car that needs to know where the pedestrian is, or a doctor who wants to measure a tumor. These tasks need answers tied to places in the image, and the number of answers changes from one image to the next.

That last part is the awkward one. A network has a fixed number of outputs, and an image may contain no objects or fifty. The methods in this chapter are different ways around that problem. They keep the networks from the last chapter as a **backbone** that supplies features, and put a new kind of head on top.

## Kinds of localization

People use several words for finding things in images, and they ask for different amounts of detail.

| Task | Output |
| --- | --- |
| Object detection | a box, a class and a confidence for each object |
| Semantic segmentation | a class for every pixel, with objects of the same class merged |
| Instance segmentation | a separate mask for each object |
| Panoptic segmentation | a class for every pixel, and separate masks for things you can count |

More detail costs more to label. Drawing a box takes seconds, while tracing an outline can take minutes. So it's worth asking how little detail the application can live with.

## Intersection over union

Before training a detector we need a way to say how good a box is. Exact matches never happen, so the measure has to give partial credit.

**Intersection over union**, or IoU, divides the area two boxes share by the area they cover together. It's 1 for a perfect match and 0 for boxes that don't touch.

![Overlap at three offsets](/images/deep-learning-fundamentals/20i-intersection-over-union.png)

IoU is stricter than it looks. Shift a 10 × 10 box by one unit in each direction and it still covers 81% of the true one, yet the IoU is only 0.68. With a shift of three it falls to 0.32. Small objects suffer most, since an error of a few pixels is a large part of their size.

Detectors are usually scored by **mean average precision**. You pick an IoU threshold, such as 0.5, and count a detection as correct if it overlaps an unclaimed object of its class by at least that much. Sorting detections by confidence gives a [precision-recall curve](/tutorials/machine-learning-basics/evaluation-metrics/#precision-recall-curves) for each class, and the area under it is the average precision. The COCO benchmark averages that over classes and over thresholds from 0.5 to 0.95, so loosely placed boxes lose points.

## Two-stage detectors

The simplest detector would run a classifier on every possible box. There are far too many, so the first idea was to narrow them down.

[R-CNN](https://arxiv.org/abs/1311.2524) used a separate algorithm to propose about 2,000 regions that might contain something, and ran a convolutional network on each. It was accurate and very slow. Nearly all the work was repeated, because the regions overlap. [Fast R-CNN](https://arxiv.org/abs/1504.08083) runs the network once on the whole image and cuts the regions out of its feature map. [Faster R-CNN](https://arxiv.org/abs/1506.01497) replaced the separate proposal algorithm with a small network that shares the same features.

That network introduced **anchors**. At every position of the feature map, it considers a fixed set of boxes with different sizes and shapes. For each one it predicts whether there's an object and how the box should be adjusted to fit. Predicting a small correction to a sensible guess is much easier than predicting coordinates from nothing.

## One-stage detectors

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/detection-and-segmentation/#one-stage-detectors" data-from="Nearly all of those boxes contain background" data-to="drown out the few hard ones.">Why did early one-stage detectors struggle with easy background?</p>
</aside>

Two stages take time, and video needs an answer many times per second. **One-stage** detectors such as [YOLO](https://arxiv.org/abs/1506.02640) skip the proposals and predict classes and boxes for every position of the feature map in a single pass.

This creates a lopsided training problem. A detector may look at 100,000 candidate boxes in one image. Nearly all of those boxes contain background, and each one contributes a little to the loss. Together they drown out the few hard ones.

Some arithmetic makes the point. Suppose 100,000 background boxes are already classified correctly with a probability of 0.99, and 10 objects are badly missed, with a probability of 0.1 for the right class. In cross entropy the easy boxes add up to about 1,005, and the ten that matter add up to 23.

[Focal loss](https://arxiv.org/abs/1708.02002) scales each example's loss by how wrong it is:

$$
L = -(1 - p)^2 \ln p
$$

Here $p$ is the probability given to the right class. At 0.99 the factor is 0.0001. The background now adds up to 0.1 and the missed objects to 18.7, so training attends to them. This made one-stage detectors as accurate as two-stage ones, and it helps in other problems with many easy negatives.

Objects also vary in size. A **feature pyramid** makes predictions at several resolutions and passes information from the coarse maps down to the fine ones, so that small objects get both detail and context.

## Non-maximum suppression

Detectors that look everywhere find the same object many times. Neighboring positions all notice the dog and each reports a slightly different box.

**Non-maximum suppression**, or NMS, cleans this up. Keep the most confident box, drop every other box of that class that overlaps it too much, and repeat with what's left.

```python
def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)

def nms(boxes, scores, limit=0.5):
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    kept = []
    for i in order:
        if all(iou(boxes[i], boxes[k]) <= limit for k in kept):
            kept.append(i)
    return kept

boxes = [(10, 10, 50, 50), (12, 12, 52, 52), (8, 14, 48, 54), (60, 20, 90, 60), (62, 18, 92, 58)]
scores = [0.95, 0.90, 0.75, 0.80, 0.60]
print(nms(boxes, scores))   # [0, 3]
```

The first three boxes cover one object and the last two another, so two survive. The limit is a compromise. In a crowd, two people standing close together can overlap so much that one of them gets deleted.

[DETR](https://arxiv.org/abs/2005.12872) avoids the step altogether. It uses a [transformer](/tutorials/deep-learning-fundamentals/attention-and-transformers/) to output a fixed set of 100 predictions, many of them "no object", and during training it matches them one to one with the real objects. Since a duplicate has nothing to match, the network learns not to produce any.

## Semantic segmentation

To label every pixel, we need an output as large as the input. Classification networks go the other way and shrink the image until only a few cells remain.

The [fully convolutional network](https://arxiv.org/abs/1411.4038) kept the shrinking, since it provides context cheaply, and added layers that grow the map back. Growing can be done by repeating or interpolating values and then applying a convolution, or with a **transposed convolution**, which learns how to spread each value over a larger area. The second kind can leave [checkerboard patterns](https://distill.pub/2016/deconv-checkerboard/) when its filters overlap unevenly.

The trouble is that precise positions were thrown away on the way down. Interpolating a 6 × 6 map gives smooth blobs, whatever you do with it.

## U-Net

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/detection-and-segmentation/#u-net" data-from="The deep layers know what something is" data-to="know exactly where its edges are.">Why does U-Net join early features to late ones?</p>
</aside>

What's missing at the end was available at the start. The deep layers know what something is, and the early ones know exactly where its edges are. [U-Net](https://arxiv.org/abs/1505.04597) connects them by copying each feature map from the shrinking half across to the growing half at the same resolution.

![The layout of a small U-Net](/images/deep-learning-fundamentals/20i-u-net.png)

These skip connections differ from residual ones in two ways. They join maps side by side as extra channels, where a residual connection adds them. And they span most of the network.

We trained this network on 400 noisy synthetic images with rings, disks and squares, with and without the skips. To keep the number of parameters equal at 211,316, the version without skips received zeros in their place.

![Segmentation with and without skips](/images/deep-learning-fundamentals/20i-segmentation-with-skips.png)

| IoU on 100 new images | Background | Ring | Disk | Square |
| --- | --- | --- | --- | --- |
| Without skips | 0.96 | 0.24 | 0.86 | 0.82 |
| With skips | 1.00 | 0.91 | 0.94 | 0.93 |

The large shapes do reasonably well either way, apart from ragged edges. The rings are only two pixels wide, and they nearly vanish when everything has to pass through a 6 × 6 map. U-Net was designed for medical images with few labeled examples. It's also the classic network inside [diffusion models](/tutorials/deep-learning-fundamentals/diffusion-models/).

Be careful with pixel accuracy as a score. In these images 85% of the pixels are background, so the version without skips still gets 95.8% of pixels right. IoU per class shows the failure clearly. For rare classes, people often train with **Dice loss** alongside cross entropy, since it measures overlap directly and ignores how much background there is.

## Instance masks

Semantic segmentation can't count. Two overlapping sheep become one patch of "sheep". [Mask R-CNN](https://arxiv.org/abs/1703.06870) handles this by adding a small branch to Faster R-CNN that predicts a mask inside each detected box. Detection separates the objects, and segmentation traces each one.

More recent models can be steered. [Segment Anything](https://arxiv.org/abs/2304.02643) was trained on about a billion masks. It takes a click or a rough box and returns a mask, even for kinds of objects it was never told the name of. That makes it very handy for labeling data, which is often the slowest part of such a project.

## Key takeaways

- IoU measures overlap and punishes small offsets, especially for small objects.
- Two-stage detectors propose regions and then classify them. One-stage detectors do both in one pass and need something like focal loss to cope with all the background.
- NMS removes duplicates and can also remove real neighbors in crowded scenes.
- Segmentation networks shrink the image for context and grow it back for detail. Skip connections return the positions that shrinking loses.
- Report IoU per class. Pixel accuracy looks good whenever the background is large.

Images have a fixed size and a layout that's visible all at once. Text and sound arrive in order and can go on for any length, which calls for a network with some form of memory.
