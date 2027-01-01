---
title: "Generative Adversarial Networks"
description: "Training a generator against a discriminator: the minimax game, loss choices, mode collapse, gradient penalties, conditional GANs and evaluation."
sidebar:
  order: 16
  label: "GANs"
lastUpdated: 2026-12-31
---

Pixel-by-pixel errors are a poor judge of images. Shift a sharp photo by one pixel and the error is large, though nobody would notice. Blur it and the error is small, though everybody would. To generate convincing images, we need a loss that cares about what makes them look real, and nobody knows how to write one down.

A generative adversarial network learns that loss too. One network makes images while a second one tries to tell them apart from real ones, and each improves by exploiting the weaknesses of the other. For several years this produced the sharpest images by far. It's also notoriously hard to train, and the reasons are instructive in their own right.

## Two networks

The setup in the [original paper](https://arxiv.org/abs/1406.2661) is often compared to a forger and a detective. The **generator** $G$ takes random noise $z$ and turns it into an image $G(z)$. The **discriminator** $D$ takes an image and outputs the probability that it's real. It's an ordinary binary classifier, trained on a mix of real and generated images.

The discriminator wants to be right and the generator wants it to be wrong. In one formula:

$$
\min_G \max_D \;\; \mathbb{E}_{x}\big[\ln D(x)\big] + \mathbb{E}_{z}\big[\ln(1 - D(G(z)))\big]
$$

The generator never sees a real image. All it knows comes from the discriminator's gradient, which says how to change each pixel to look more real. This is why it can avoid the blur of a [VAE](/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/#blur-and-collapse). A blurry average is easy to spot as fake, while any one sharp image will do.

Training alternates. Update the discriminator on a batch of real and fake images, then update the generator to fool it, and repeat.

## What the game achieves

It isn't obvious that two networks fighting each other should end up anywhere useful. In an idealized version they do.

Hold the generator still and ask for the best possible discriminator. At a point where real data has density $p$ and generated data has density $q$, its best answer is

$$
D = \frac{p}{p + q}
$$

If real images are three times as common there as fakes, it should say 0.75. Plugging this in turns the generator's goal into a measure of the distance between $p$ and $q$, called the Jensen-Shannon divergence, which is zero only when the two are equal. At that point the discriminator can do no better than 0.5 everywhere.

So with unlimited capacity and a perfect discriminator at each step, the generator would learn the data distribution exactly. Real training has neither. The two networks take small steps against moving opponents, and nothing guarantees that they settle down.

## The generator's loss

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/generative-adversarial-networks/#the-generators-loss" data-from="Early on, the discriminator easily spots" data-to="almost nothing to learn from.">Why isn't the original generator loss used in practice?</p>
</aside>

The formula above runs into trouble right away. Early on, the discriminator easily spots the generator's clumsy attempts and gives them scores close to 0. In that region $\ln(1 - D)$ is almost flat, so the generator gets almost nothing to learn from.

![Two generator losses](/images/deep-learning-fundamentals/20p-generator-losses.png)

The standard solution is to have the generator maximize $\ln D(G(z))$, which is steep exactly where the original is flat. In terms of the discriminator's raw score before the sigmoid, when a fake gets $D = 0.01$, the original loss has a slope of 0.01 and the new one has 0.99. Both versions agree on which direction is better. This is called the **non-saturating loss**, and it's what people usually mean by a standard GAN.

In code, both losses are ordinary binary cross entropy with the labels swapped for the generator.

```python
import torch
from torch import nn
import torch.nn.functional as F

def mlp(a, b):
    return nn.Sequential(nn.Linear(a, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, b))

torch.manual_seed(0)
G, D = mlp(4, 2), mlp(2, 1)
opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.9))
opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.9))
ones, zeros = torch.ones(128, 1), torch.zeros(128, 1)
bce = F.binary_cross_entropy_with_logits

for step in range(1500):
    real = torch.randn(128, 2) * 0.3 + torch.tensor([2.0, -1.0])
    fake = G(torch.randn(128, 4))

    loss_d = bce(D(real), ones) + bce(D(fake.detach()), zeros)   # detach, so G isn't changed here
    opt_d.zero_grad(); loss_d.backward(); opt_d.step()

    loss_g = bce(D(fake), ones)
    opt_g.zero_grad(); loss_g.backward(); opt_g.step()

center = G(torch.randn(2000, 4)).mean(0)
print((center - torch.tensor([2.0, -1.0])).abs().max().item() < 0.5)   # True
```

## Mode collapse

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/generative-adversarial-networks/#mode-collapse" data-from="The loss never asks for variety" data-to="one image at a time.">Why might a generator keep producing the same few outputs?</p>
</aside>

A generator only needs to fool the discriminator, and it can do that with a small repertoire. If it finds one kind of image that passes, it can produce that over and over. The loss never asks for variety directly, since the discriminator judges one image at a time. This failure is called **mode collapse**.

When the discriminator catches on and learns to reject that kind, the generator jumps to another. The two can chase each other around without the generator ever covering everything.

To watch it happen, we trained a GAN on points that form eight small clusters in a ring.

![Cluster coverage during training](/images/deep-learning-fundamentals/20p-mode-coverage.png)

The upper row shows one of four runs without any safeguards. It covers seven clusters early on, and after 6,000 steps only two are left. Two other runs fell to four and five clusters, and the fourth kept all eight. The points themselves look better and better the whole time. In the collapsed run, 93% of them end up close to a real cluster. Judging by the quality of single samples, you'd think training was going well.

## Stabilizing training

Much research went into making the fight less erratic, and most of the lasting ideas limit how sharp the discriminator can get. If it changes abruptly from "fake" to "real" over a tiny distance, its gradients are huge in some places and zero in others, which gives the generator bad directions.

The **Wasserstein GAN** replaced the classifier with a network that outputs a score, and measures how far the generated points would have to be moved to match the real ones. That distance keeps giving useful directions even when the two sets don't overlap. It's only valid if the score can't change too quickly, which was first enforced by [clipping the weights](https://arxiv.org/abs/1701.07875) and later by a [penalty on the gradient](https://arxiv.org/abs/1704.00028).

A simpler version keeps the ordinary loss and [penalizes the discriminator's gradient](https://arxiv.org/abs/1801.04406) at real images. That's what the lower row of the figure uses, with everything else unchanged. All four runs covered all eight clusters from step 1,000 to the end.

Beyond that, some practical habits help. Use Adam with a lower momentum, such as 0.5 or 0. Keep a moving average of the generator's weights for the final samples. Avoid batch norm in the discriminator when you use a gradient penalty, since it ties the examples of a batch together.

Don't expect the loss curves to tell you much. Both networks are scored against an opponent that keeps changing, so a steady loss can go with improving images and a falling one with collapse. Look at samples regularly.

## Conditional generation

A random image is rarely what you want. To control the output, give both networks some extra information, such as a class label. The generator has to produce an image of that class, and the discriminator checks whether the image is real and matches its label.

The condition can be a whole image. [Pix2pix](https://arxiv.org/abs/1611.07004) learns to turn sketches into photos or maps into satellite images from matched pairs. Here the adversarial loss is combined with a pixel loss. The pixel loss keeps the overall layout right, and the discriminator supplies realistic detail. [CycleGAN](https://arxiv.org/abs/1703.10593) drops the need for pairs. It translates from one set to the other and back, and asks to recover the original, so it can learn from a pile of horse photos and a pile of zebra photos.

[StyleGAN](https://arxiv.org/abs/1812.04948) feeds the noise into every layer of the generator. Early layers then control pose and face shape, and late ones control color and fine texture. Its portraits of people who don't exist became widely known.

## Evaluating generators

There's no test accuracy for a generator, and unlike a VAE, a GAN doesn't give a probability for held-out images. Looking at samples is necessary and can mislead you, because you won't notice what's missing.

The usual score is the **Fréchet inception distance**, or [FID](https://arxiv.org/abs/1706.08500). It passes real and generated images through a pretrained classifier, describes each set of features by its mean and covariance, and measures how far apart the two descriptions are. Lower is better. It drops when images get more realistic and also when they get more varied, so it catches mode collapse.

It depends on the number of images and on details such as how they were resized, so only compare values computed in the same way. It also won't tell you whether the generator has memorized its training data. Finding the closest training image for some samples is a simple check.

## GANs today

[Diffusion models](/tutorials/deep-learning-fundamentals/diffusion-models/) have taken over most image generation. They're far easier to train and cover the variety of the data better. GANs keep one big advantage, which is that they produce an image in a single pass, where diffusion needs many.

The adversarial idea has outlived the original models. A discriminator is often added to other losses to sharpen the output. The autoencoders inside image generators are trained like that, as are many systems for enlarging images and for speech. It's also used to teach a slow diffusion model to work in one or a few steps.

The realism brings obvious risks, since the same methods make fake portraits and videos of real people. Anyone who releases such a system should think about consent and labeling before launch.

## Key takeaways

- A generator learns from a discriminator's gradient, so the loss adapts to whatever still looks fake.
- In theory the game ends with the generator matching the data. In practice nothing guarantees it.
- The non-saturating loss gives strong gradients when the generator is still bad.
- Mode collapse hides behind good-looking samples. Three of our four plain runs lost clusters, and a gradient penalty prevented it every time.
- Judge generators on both quality and variety, using FID along with your own eyes.

Turning noise into an image in a single leap is hard to learn. The next chapter breaks it into hundreds of small steps, each of which is ordinary regression.
