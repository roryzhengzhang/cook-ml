---
title: "Deep Learning Fundamentals"
description: "How deep networks are built and trained, from optimization and normalization to convolutional networks, transformers and generative models."
sidebar:
  order: 0
  label: "Overview"
lastUpdated: 2026-12-31
---

Deep learning is behind most of the recent progress in reading images, understanding speech and generating text. The building blocks are surprisingly few. Layers, gradients and a loss appear in every chapter here, and what changes is how they're arranged and what the network is asked to predict.

This tutorial covers the essentials in five parts. It begins with what makes deep networks trainable, then moves through the main architectures for images, sequences and graphs. After that come ways to learn with few labels, models that generate new data, and the question of when a network can be trusted. Most chapters include small experiments that run on a laptop, and they report what happened, including the times when a popular method didn't help.

The material assumes what [Machine Learning Fundamentals](/tutorials/machine-learning-basics/) covers, especially [gradient descent](/tutorials/machine-learning-basics/linear-regression/#gradient-descent), [overfitting](/tutorials/machine-learning-basics/generalization/) and its introduction to [neural networks](/tutorials/machine-learning-basics/neural-networks/). Some Python helps with the code, which uses PyTorch and is never needed to follow the ideas.

## Training deep networks

| Chapter | What it covers |
| --- | --- |
| [1. Deep Networks](/tutorials/deep-learning-fundamentals/deep-networks/) | What extra layers buy, and why a good network can still be hard to find |
| [2. Automatic Differentiation](/tutorials/deep-learning-fundamentals/automatic-differentiation/) | How libraries compute every gradient, with a working engine in a few lines |
| [3. Optimization](/tutorials/deep-learning-fundamentals/optimization/) | Momentum, Adam, gradient noise and learning rate schedules |
| [4. Initialization and Normalization](/tutorials/deep-learning-fundamentals/initialization-and-normalization/) | Keeping signals in range, and the shortcuts that made real depth possible |
| [5. Regularization](/tutorials/deep-learning-fundamentals/regularization/) | Keeping a network that could memorize everything from doing so |
| [6. Training in Practice](/tutorials/deep-learning-fundamentals/training-in-practice/) | First checks, loss curves and bugs that don't announce themselves |

## Images

| Chapter | What it covers |
| --- | --- |
| [7. Convolutional Networks](/tutorials/deep-learning-fundamentals/convolutional-networks/) | Channels, padding, stride and how much of the image a unit can see |
| [8. CNN Architectures](/tutorials/deep-learning-fundamentals/cnn-architectures/) | The ideas that lasted, from VGG and ResNet to ConvNeXt |
| [9. Detection and Segmentation](/tutorials/deep-learning-fundamentals/detection-and-segmentation/) | Finding objects and labeling every pixel |

## Sequences and graphs

| Chapter | What it covers |
| --- | --- |
| [10. Recurrent Networks](/tutorials/deep-learning-fundamentals/recurrent-networks/) | Embeddings, hidden states, and why long memory is difficult |
| [11. Attention and Transformers](/tutorials/deep-learning-fundamentals/attention-and-transformers/) | Looking things up instead of remembering them, for text and images |
| [12. Graph Neural Networks](/tutorials/deep-learning-fundamentals/graph-neural-networks/) | Learning from connections between molecules, people or pages |

## Learning with fewer labels

| Chapter | What it covers |
| --- | --- |
| [13. Transfer Learning](/tutorials/deep-learning-fundamentals/transfer-learning/) | Adapting a trained network to a new task, and when that backfires |
| [14. Self-Supervised Learning](/tutorials/deep-learning-fundamentals/self-supervised-learning/) | Getting useful features from data that nobody has labeled |

## Generative models and reliability

| Chapter | What it covers |
| --- | --- |
| [15. Autoencoders and VAEs](/tutorials/deep-learning-fundamentals/autoencoders-and-vaes/) | Compressing data into codes, and making the codes fit for sampling |
| [16. Generative Adversarial Networks](/tutorials/deep-learning-fundamentals/generative-adversarial-networks/) | Training a generator against a critic, and how that goes wrong |
| [17. Diffusion Models](/tutorials/deep-learning-fundamentals/diffusion-models/) | Generating by removing noise step by step |
| [18. Robustness and Interpretability](/tutorials/deep-learning-fundamentals/robustness-and-interpretability/) | Shortcuts, attacks, overconfidence and looking inside |

## Sources

The selection and order of topics draw on several standard courses and books. Among them are [*Deep Learning*](https://www.deeplearningbook.org/) by Goodfellow, Bengio and Courville, [*Dive into Deep Learning*](https://d2l.ai/), Simon Prince's [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/), Stanford's [CS231n](https://cs231n.stanford.edu/), MIT's [6.S191](https://introtodeeplearning.com/) and the [NYU course](https://atcold.github.io/NYU-DLSP21/) by Yann LeCun and Alfredo Canziani. The explanations, code and experiments were made for this tutorial.

## Related tutorials

[LLM Fundamentals](/tutorials/llm-fundamentals/) applies transformers to language, and [LLM Deep Dive](/tutorials/llm-deep-dive/) goes into training and serving them at scale. [Reinforcement Learning Fundamentals](/tutorials/rl-fundamentals/) covers learning from rewards, including [deep Q-networks](/tutorials/rl-fundamentals/deep-q-networks/) and [policy gradients](/tutorials/rl-fundamentals/policy-gradients/).
