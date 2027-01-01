---
title: "Autoencoders and VAEs"
description: "Compressing data with autoencoders, and turning them into generators with a smooth latent space, the evidence lower bound and the reparameterization trick."
sidebar:
  order: 15
  label: "Autoencoders and VAEs"
lastUpdated: 2026-12-31
---

A classifier throws away nearly everything about its input and keeps one label. A model that generates images needs the opposite. It has to know what a plausible image looks like, in all its variety, and be able to produce one on demand.

Describing every possible image directly is hopeless, because there are far too many combinations of pixels and almost all of them are noise. Real images vary in a much smaller number of ways. For a face these might be the angle, the lighting, the age and the expression. If a network could find such a short description and turn it back into an image, we could make new images by inventing new descriptions. This chapter builds such a model in two steps, first a compressor and then a generator.

## Autoencoders

To find a short description without being told what it should contain, we can use the image itself as the target. An **autoencoder** has an **encoder** that maps the input $x$ to a short code $z$ and a **decoder** that maps the code back to a reconstruction $\hat{x}$. Both are trained together to make the squared difference between $x$ and $\hat{x}$ small.

The code is a **bottleneck**. If it were as large as the input, the network could copy the pixels through and learn nothing. With only a few numbers to spend, it has to keep what matters most for rebuilding the image.

If both parts were linear, the best solution would span the same directions as [principal component analysis](/tutorials/machine-learning-basics/dimensionality-reduction/#principal-component-analysis). Nonlinear layers let the codes follow curved patterns, so the same number of values can capture more.

Autoencoders are useful without generating anything. A large reconstruction error is a warning that an input looks unlike the training data, which helps to find defects or unusual transactions. A **denoising autoencoder** gets a noisy input and has to return the clean one. That version is an ancestor of [diffusion models](/tutorials/deep-learning-fundamentals/diffusion-models/).

## Gaps in the code space

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/#gaps-in-the-code-space" data-from="Nothing in the loss says anything about codes" data-to="between or far from the ones it has seen.">Why can't we generate good images by decoding random codes from a plain autoencoder?</p>
</aside>

It's tempting to pick a random code, decode it and call the result a new image. With a plain autoencoder this is a gamble.

The network was only ever asked to decode codes that came from real images. Nothing in the loss says anything about codes that lie between or far from the ones it has seen. The encoder can also scatter its codes anywhere it likes, so we don't even know which region to sample from.

![Codes learned by two models](/images/deep-learning-fundamentals/20o-latent-spaces.png)

On the left are the codes of a plain autoencoder that squeezes 8 × 8 digits into two numbers. They stretch from about −17 to 18, with some digits packed tightly and others spread over a wide area. The model on the right fills a compact region around zero. That one is a variational autoencoder.

## Variational autoencoders

The fix is to ask for two things at once. The codes should allow good reconstructions, and together they should fill a simple, known shape that we can sample from. A **variational autoencoder**, or [VAE](https://arxiv.org/abs/1312.6114), does this by making the encoder output a small cloud where the plain autoencoder outputs a point.

For each input, the encoder gives a mean $\mu$ and a standard deviation $\sigma$ for every code dimension. The code is drawn at random from that [normal distribution](/tutorials/machine-learning-basics/probability-and-statistics/#the-normal-distribution), and the decoder has to rebuild the input from whatever comes out. Since nearby codes must all decode to something sensible, the space becomes smooth.

Left alone, the encoder would shrink the clouds back to points and move them far apart. So a second term in the loss pulls each cloud toward the standard normal distribution, with mean 0 and standard deviation 1:

$$
L = \underbrace{\frac{\lVert x - \hat{x} \rVert^2}{2 s^2}}_{\text{reconstruction}} + \underbrace{\frac{1}{2} \sum_j \left( \mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2 \right)}_{\text{distance from standard normal}}
$$

The constant $s$ sets how much reconstruction errors count. The second term is the [KL divergence](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#maximum-likelihood-and-kl-divergence) between the cloud and the standard normal. It's zero when $\mu = 0$ and $\sigma = 1$, where the code would say nothing about the input. Every bit of information the encoder wants to send raises this term, so it only sends what pays for itself in reconstruction.

After training, generating is simple. Draw a code from the standard normal and decode it.

## The evidence lower bound

That loss looks like a compromise someone made up. It has a deeper justification, which also explains the word "variational".

What we'd really like to do is maximize the probability the model gives to the training data. For one image, that means adding up over every code that could have produced it:

$$
p(x) = \int p(x \mid z)\, p(z)\, dz
$$

This sum can't be computed, since almost all codes contribute nothing and we don't know which ones matter. The encoder $q(z \mid x)$ acts as a guess about where to look. With it, one can show that

$$
\ln p(x) \;\ge\; \mathbb{E}_{q(z \mid x)}\big[\ln p(x \mid z)\big] - \text{KL}\big(q(z \mid x)\,\|\,p(z)\big)
$$

The right side is the **evidence lower bound**, or **ELBO**. Its first part rewards good reconstructions, and the second keeps the codes close to the distribution we'll sample from. With normal distributions, the negative of it is the loss above, up to a constant. Raising the bound pushes the true probability up from below. The gap between the two sides is the KL divergence between our guess and the ideal encoder, so a better encoder makes the bound tighter.

<details class="cm-collapse" id="where-the-bound-comes-from">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Where the bound comes from</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Multiply and divide by $q(z \mid x)$ inside the integral:

$$
\ln p(x) = \ln \mathbb{E}_{q(z \mid x)}\!\left[ \frac{p(x \mid z)\, p(z)}{q(z \mid x)} \right]
$$

The logarithm curves downward, so the log of an average is at least as large as the average of the logs. This is Jensen's inequality. Moving the log inside gives

$$
\ln p(x) \ge \mathbb{E}_{q(z \mid x)}\big[\ln p(x \mid z)\big] + \mathbb{E}_{q(z \mid x)}\!\left[ \ln \frac{p(z)}{q(z \mid x)} \right]
$$

and the last term is minus the KL divergence.

</details>

## The reparameterization trick

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/#the-reparameterization-trick" data-from="The randomness is moved into a separate input" data-to="like any other calculation.">How can gradients flow through a random draw?</p>
</aside>

There's an obstacle to training. The code is drawn at random, and you can't ask how a random draw would change if $\mu$ moved a little. Backpropagation stops there.

The way around it is to rewrite the draw. Take noise $\epsilon$ from a standard normal, and compute

$$
z = \mu + \sigma \epsilon
$$

This has exactly the right distribution. The randomness is moved into a separate input that doesn't depend on any weights, and what remains is a multiplication and an addition, which backpropagation handles like any other calculation.

```python
import torch

def vae_loss(x, encoder, decoder, s2=0.02):
    mu, log_var = encoder(x).chunk(2, dim=1)
    z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
    rebuilt = decoder(z)
    reconstruction = ((x - rebuilt) ** 2).sum(dim=1) / (2 * s2)
    kl = 0.5 * (mu ** 2 + log_var.exp() - 1 - log_var).sum(dim=1)
    return (reconstruction + kl).mean()

encoder, decoder = torch.nn.Linear(64, 4), torch.nn.Linear(2, 64)
loss = vae_loss(torch.rand(8, 64), encoder, decoder)
loss.backward()
print(encoder.weight.grad.shape)   # torch.Size([4, 64])
```

The encoder predicts the log of the variance, which can be any number, so nothing has to force it to be positive. The trick is used widely outside VAEs, for example in [reinforcement learning](/tutorials/rl-fundamentals/continuous-control/) with continuous actions.

## Generated digits

Decoding a grid of codes shows what each region of the space stands for.

![Images decoded from a grid of codes](/images/deep-learning-fundamentals/20o-decoded-grid.png)

Both grids cover codes from −2 to 2, which is where nearly all draws from a standard normal fall. The VAE fits most of the digits into this square and changes gradually from one to the next. The plain autoencoder shows only part of its range there. Its 2s and 6s live much further out, so random codes would almost never produce them.

To put a number on quality, we decoded 2,000 random codes from each model and asked a separate classifier to read them. It was over 90% sure for 69% of the VAE's digits and for 52% of the autoencoder's. Neither is great. A smooth space has to contain in-between shapes, and two numbers are very few for ten digits.

## Blur and collapse

VAEs are easy to train and give smooth codes, and their samples tend to look blurry. When several sharp images are possible for the same code, squared error is lowest at their average. An edge that could be in two places comes out as a soft one in between.

Another weakness is **posterior collapse**. If a code dimension doesn't help reconstruction enough to pay for its KL term, the encoder sets it to pure noise and the decoder ignores it. Multiplying the KL term by a weight $\beta$ makes this visible. We gave a model eight code dimensions.

| KL weight $\beta$ | Dimensions in use | Reconstruction error |
| --- | --- | --- |
| 1 | 7 of 8 | 0.011 |
| 4 | 6 of 8 | 0.015 |
| 20 | 3 of 8 | 0.040 |

For comparison, always answering with the average training image gives an error of 0.074. A larger weight gives simpler codes, and it sometimes makes single dimensions line up with recognizable properties such as slant. It costs detail. A common remedy for collapse is to start with a small weight and raise it slowly during training.

The **VQ-VAE** takes a [different route](https://arxiv.org/abs/1711.00937). Its codes are entries from a learned list, so an image becomes a small grid of symbols. A transformer can then be trained to generate those symbols as if they were words.

## Where VAEs are used

Few people generate final images with a VAE alone today. Its main job is inside larger systems. Most image generators first compress pictures with an autoencoder that has a light KL or VQ penalty, and then run a [diffusion model](/tutorials/deep-learning-fundamentals/diffusion-models/#latent-diffusion) on the codes, which are far smaller than the pixels. VAEs are also popular in science, for instance to organize measurements from thousands of cells, where a smooth and compact description is the actual goal.

## Key takeaways

- An autoencoder learns a short code by rebuilding its input through a bottleneck.
- Its code space can have gaps and no known shape, so decoding random codes is unreliable.
- A VAE encodes each input as a small cloud and pulls the clouds toward a standard normal, which makes sampling easy.
- The loss is the negative of a lower bound on the log probability of the data.
- Writing a random draw as $\mu + \sigma\epsilon$ lets gradients pass through it.
- Expect smooth results with some blur, and check whether all code dimensions are being used.

The blur comes from the loss, which compares images pixel by pixel. What if another network judged whether the result looks real?
