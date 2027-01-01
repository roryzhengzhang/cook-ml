---
title: "Diffusion Models"
description: "Generating data by removing noise step by step: the forward process, noise prediction, sampling, guidance, latent diffusion and flow matching."
sidebar:
  order: 17
  label: "Diffusion Models"
lastUpdated: 2026-12-31
---

Destroying an image is easy. Add a little random noise, then a little more, and after enough rounds nothing is left of it. Creating an image from nothing is hard. Diffusion models connect the two by learning to undo the destruction one small step at a time.

Each of those steps is a modest task. Given a slightly noisy picture, guess the noise. That's plain regression, with a fixed target and a loss that goes down steadily, and there's no opponent to balance as in a [GAN](/tutorials/deep-learning-fundamentals/generative-adversarial-networks/). Repeat the step a few hundred times and pure noise turns into something new. This recipe is behind most of today's image and video generators, and it's also used for audio, molecules and [robot actions](/tutorials/rl-fundamentals/imitation-learning/#expressive-policies).

## Adding noise

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/diffusion-models/#adding-noise" data-from="We can jump straight to any step" data-to="no need to go through the earlier ones.">Do you have to add noise step by step during training?</p>
</aside>

The destruction has to be gradual and well understood, because the model will be trained on every stage of it. The **forward process** starts from a real example $x_0$ and takes $T$ small steps. Each one shrinks the current values slightly and adds fresh normal noise, with the amount at step $t$ set by a small number $\beta_t$:

$$
x_t = \sqrt{1 - \beta_t}\; x_{t-1} + \sqrt{\beta_t}\; \epsilon_t
$$

The shrinking keeps the overall size steady. Sums of normal noise are again normal, so many steps can be combined into one. We can jump straight to any step with

$$
x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \epsilon
$$

where $\bar\alpha_t$ is the product of all $1 - \beta$ up to step $t$. There's no need to go through the earlier ones.

The sequence of $\beta$ values is called the **noise schedule**. In our example below, $T$ is 200. At step 50 the data is scaled by 0.85 and the noise by 0.52. At step 100 those become 0.53 and 0.85, and at step 200 the data's share is down to 0.08. By then the result can hardly be told apart from pure noise, and that matters, because pure noise is where generation will start.

![Noising and generating](/images/deep-learning-fundamentals/20q-noising-and-generating.png)

The upper row shows this process for points on two crescents. The lower row is a trained model running the other way, starting from random points.

## Predicting the noise

To go backward we need to know which part of a noisy example is noise. So that's what the network learns. It receives $x_t$ and the step number $t$ and outputs a guess $\epsilon_\theta(x_t, t)$ of the noise that was mixed in. The loss is the squared error:

$$
L = \mathbb{E}\, \big\lVert \epsilon - \epsilon_\theta(x_t, t) \big\rVert^2
$$

One training step picks a real example, a random $t$ and some noise, mixes them, and compares the guess with the noise that was used. A single network handles all noise levels. The step number tells it which kind of problem it's facing. At high noise it can only decide the rough layout, and at low noise it fills in fine detail.

The loss never gets near zero, and that's expected. A noisy point could have come from many clean ones, and the best guess is their average. Our model settled at 0.27.

This simple loss comes from [Ho and colleagues](https://arxiv.org/abs/2006.11239) in 2020. It can be derived from the same [lower bound](/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/#the-evidence-lower-bound) as a VAE, treating every noisy version as a code. The exact bound puts different weights on the noise levels, and dropping those weights gave better images.

<details class="cm-collapse" id="noise-prediction-and-the-score">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Noise prediction and the score</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

There's a second way to see what the network learns. The **score** of a distribution is the gradient of its log density with respect to the data, $\nabla_x \ln p(x)$. At any point, it's the direction in which the data becomes more plausible.

For noisy data at step $t$, the best possible noise guess and the score are related by

$$
\nabla_x \ln p_t(x) = -\frac{\epsilon_\theta(x, t)}{\sqrt{1 - \bar\alpha_t}}
$$

So predicting noise amounts to learning which way the real data lies, at every level of blur. Sampling follows these arrows. In the limit of very many tiny steps, the process becomes a [stochastic differential equation](https://arxiv.org/abs/2011.13456), and there's a matching ordinary one without randomness that leads to the same distribution.

</details>

## Sampling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/diffusion-models/#sampling" data-from="each guess is an average over many possibilities" data-to="corrected along the way.">Why not remove all the noise in a single step?</p>
</aside>

If the network can guess the noise, why not subtract all of it at once? At high noise, each guess is an average over many possibilities, so a single jump lands on a blurry mixture. Small steps let the picture become clearer gradually, and early mistakes can be corrected along the way.

Start with pure noise $x_T$. At each step, remove a small part of the predicted noise and add back a bit of fresh noise:

$$
x_{t-1} = \frac{1}{\sqrt{1 - \beta_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t) \right) + \sqrt{\beta_t}\; z
$$

The last step leaves out the fresh noise $z$. Adding noise while trying to remove it seems backward, but without it this particular rule would drift toward averages and lose variety. Here's the whole method on a toy dataset.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)
T = 100
beta = torch.linspace(1e-4, 0.1, T)
abar = torch.cumprod(1 - beta, 0)

def sample_data(n):                       # points on a circle
    a = 2 * math.pi * torch.rand(n)
    return torch.stack([a.cos(), a.sin()], 1)

net = nn.Sequential(nn.Linear(3, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
predict = lambda x, t: net(torch.cat([x, t[:, None] / T], 1))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)

for step in range(3000):                  # training
    x0, t, noise = sample_data(256), torch.randint(T, (256,)), torch.randn(256, 2)
    a = abar[t][:, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * noise
    loss = ((predict(xt, t) - noise) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

with torch.no_grad():                     # sampling
    x = torch.randn(1000, 2)
    for t in reversed(range(T)):
        eps = predict(x, torch.full((1000,), t))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / (1 - beta[t]).sqrt()
        if t > 0:
            x += beta[t].sqrt() * torch.randn_like(x)

print((x.norm(dim=1) - 1).abs().median().item() < 0.1)   # True, most samples lie on the circle
```

## Fewer steps

Calling a large network a thousand times for one image is slow. Most of the work on sampling has gone into needing fewer calls, without retraining.

[DDIM](https://arxiv.org/abs/2010.02502) removes the randomness. From the current noise guess it estimates the clean example, then mixes the same noise back in at a lower level. That level can be many steps away. On our crescents, we measured how far generated points typically lie from real ones. With 50 steps the distance was 0.012, and it was the same with 20 and 10. With 5 steps it grew to 0.053 and with 2 to 0.144. So on this easy problem, a tenth of the steps or fewer does the job. For large image models, 20 to 50 steps are typical.

Getting down to one to four steps usually takes extra training, in which a student network learns to reproduce many steps of a teacher in one. [Consistency models](https://arxiv.org/abs/2303.01469) are one example.

## Guidance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/diffusion-models/#guidance" data-from="The difference between the two guesses" data-to="exaggerates it.">What does classifier-free guidance do with its two predictions?</p>
</aside>

To ask for something specific, give the network a condition $c$ as an extra input, such as a class or an encoded text. In practice, models trained this way follow the request only loosely.

**Classifier-free guidance** strengthens it. During training, the condition is dropped at random some of the time, so that one network learns to predict with and without it. When sampling, compute both guesses and combine them with a **guidance scale** $w$:

$$
\hat\epsilon = \epsilon_\theta(x_t) + w \big( \epsilon_\theta(x_t, c) - \epsilon_\theta(x_t) \big)
$$

The difference between the two guesses shows what the condition contributes. A scale of 1 uses it as it is, and a larger one exaggerates it.

![Samples at different guidance scales](/images/deep-learning-fundamentals/20q-guidance.png)

Here the condition asks for the upper crescent. At a scale of 1 the samples cover all of it. At 4 they're all on the right crescent too, but they crowd toward its left side, away from the other one, and the far right end is nearly empty. Their horizontal spread drops from 1.15 to 0.92. Image generators show the same exchange. More guidance matches the prompt better, and the results look more alike and sometimes oversaturated. Common scales for text prompts lie between about 3 and 8. The [original paper](https://arxiv.org/abs/2207.12598) measures the trade-off on ImageNet.

Guidance needs two network calls per step, which doubles the cost.

## Latent diffusion

A 1024 × 1024 color image has over three million values, and running hundreds of steps on all of them is wasteful. Much of that data is fine texture that has little to do with what the picture shows.

[Latent diffusion](https://arxiv.org/abs/2112.10752) first trains an [autoencoder](/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/#where-vaes-are-used) that compresses images, typically by a factor of 8 in each direction. Diffusion runs on the compressed codes, and the decoder turns the final code into pixels. Stable Diffusion works this way. A text encoder turns the prompt into vectors, and the noise predictor reads them through [cross-attention](/tutorials/deep-learning-fundamentals/attention-and-transformers/#encoders-and-decoders).

The noise predictor used to be a [U-Net](/tutorials/deep-learning-fundamentals/detection-and-segmentation/#u-net), which suits the task since input and output have the same size. Newer systems often use a [transformer on patches of the code](https://arxiv.org/abs/2212.09748), which scales better with more compute. The autoencoder sets a ceiling on quality. Small text and distant faces often come out wrong partly because the compression can't represent them.

## Flow matching

The noise schedule and its square roots make the theory heavier than it needs to be. A more recent formulation gets to the same place by a more direct path.

[Flow matching](https://arxiv.org/abs/2210.02747) draws a straight line from a noise sample $\epsilon$ to a data example $x_0$. With time $s$ running from 0 to 1, a point on the line and its velocity are

$$
x_s = (1 - s)\,\epsilon + s\,x_0 \qquad v = x_0 - \epsilon
$$

The network learns to predict the velocity from $x_s$ and $s$ with squared error. To generate, start from noise and follow the predicted velocity in small steps. The lines for different pairs cross, and the network learns the average velocity at each point, so the actual paths are curved. They tend to be straighter than in standard diffusion, though, and fewer steps are needed.

With normal noise, the two approaches are closely related, and one can be converted into the other by rescaling. Several recent image and video models use the flow version because it's simpler to work with.

## Comparing generative models

Every family of generators makes a different sacrifice, so the best choice depends on what you can give up.

| | Training | Sampling | Typical weakness |
| --- | --- | --- | --- |
| VAE | stable | one pass | blurry samples |
| GAN | delicate | one pass | missing variety |
| Autoregressive | stable | one pass per token | slow for large outputs |
| Diffusion and flow | stable | tens of passes | cost per sample |

Autoregressive models generate one piece at a time, as [language models](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/) do. They also give exact probabilities, which makes them easy to evaluate.

Large generators can reproduce training images almost exactly, mostly those that appeared many times in the data. Removing duplicates before training lowers that risk. Questions about consent and copyright in the training data remain unsettled in many places.

## Key takeaways

- The forward process mixes data with noise, and a closed formula jumps to any noise level directly.
- The network learns to predict the noise with squared error, which makes training stable.
- Sampling removes noise in many small steps. Methods such as DDIM need far fewer of them.
- Guidance exaggerates the effect of a condition and trades variety for a closer match.
- Latent diffusion saves most of the cost by working on compressed codes.
- Flow matching learns velocities along straight lines between noise and data and is closely related to diffusion.

Whether a model generates images or reads X-rays, good average results don't tell you when to trust it. The last chapter looks at how networks fail, and at ways to see inside them.
