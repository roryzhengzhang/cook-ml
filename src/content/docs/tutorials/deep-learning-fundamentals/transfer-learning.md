---
title: "Transfer Learning"
description: "Reusing a trained network for a new task: frozen features, fine-tuning, layer-wise learning rates, domain gaps, negative transfer and forgetting."
sidebar:
  order: 13
  label: "Transfer Learning"
lastUpdated: 2026-12-31
---

Training a good image network from nothing takes a million labeled pictures. Most projects have a few hundred. If every new problem had to start from random weights, deep learning would belong to a handful of companies with enormous datasets.

Fortunately much of what a network learns isn't specific to its task. Edges, textures and shapes are useful whether you're sorting dog breeds or spotting cracks in concrete. **Transfer learning** starts from a network that someone else has trained on a large dataset and adapts it to yours. It's how most deep learning is done in practice, and for small datasets it should usually be the first thing you try.

## General and specific layers

Whether a feature can be reused depends on where in the network it sits. Early layers respond to simple patterns that occur in every image. The last ones are tuned to the classes of the original task, and the output layer is useless for anything else.

[Yosinski and colleagues](https://arxiv.org/abs/1411.1792) measured this by copying the first few layers of one network into another and training the rest. The early layers transferred almost perfectly between tasks. The later ones transferred less well, and the loss was larger when the two tasks were less alike.

So the standard procedure is to remove the output layer, called the **head**, and attach a fresh one for the new classes. Everything before it, the **backbone**, keeps its trained weights. The question that remains is how much of the backbone to change.

## Frozen features

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/transfer-learning/#frozen-features" data-from="you can run every image through the backbone once" data-to="trains in seconds.">Why is training on frozen features so fast?</p>
</aside>

The cautious answer is not to change it at all. Keep the backbone fixed, treat its output as features, and train only the new head. This is called **feature extraction** or **linear probing**.

With only a few thousand weights to fit, overfitting is much less of a danger. It's fast as well. Since the features never change, you can run every image through the backbone once, store the results, and then fit a logistic regression that trains in seconds.

The limit is just as clear. If the features don't separate your classes, the head can't fix it. Linear probing makes an excellent baseline, and it also tells you how well a pretrained model suits your data.

## Fine-tuning

The bolder option is to keep training the whole network on the new data. That's **fine-tuning**, and it usually gives the best accuracy once you have more than a handful of examples per class.

It needs a gentle hand. The pretrained weights are valuable and a few large steps can wreck them. Learning rates for the backbone are typically ten times smaller than for training from scratch. The new head starts from random weights and can take larger steps.

Random heads cause one more problem. At the start, their errors send large and meaningless gradients into the backbone. A simple remedy is to train the head alone for a while, then unfreeze the rest. Some people go further and use smaller rates for earlier layers, since those need the least change.

```python
import torch
from torch import nn

backbone = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())   # pretend it's pretrained
head = nn.Linear(64, 5)

for p in backbone.parameters():       # stage 1, only the head learns
    p.requires_grad = False
opt = torch.optim.AdamW(head.parameters(), lr=1e-3)

for p in backbone.parameters():       # stage 2, everything learns, the backbone slowly
    p.requires_grad = True
opt = torch.optim.AdamW([
    {'params': backbone[0].parameters(), 'lr': 1e-5},
    {'params': backbone[2].parameters(), 'lr': 3e-5},
    {'params': head.parameters(), 'lr': 1e-3},
])
print([g['lr'] for g in opt.param_groups])   # [1e-05, 3e-05, 0.001]
```

Networks with [batch norm](/tutorials/deep-learning-fundamentals/initialization-and-normalization/#batch-normalization) need some care here. Setting `requires_grad` to False doesn't stop the running averages from updating. If you fine-tune with small batches, put those layers in evaluation mode so they keep their original statistics.

Preprocess your images exactly as the pretrained model's were. Using the wrong size or normalization is the most common reason for disappointing results.

## Negative transfer

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/transfer-learning/#negative-transfer" data-from="the pretrained start is worse than a random one" data-to="at every size we tried.">Can a pretrained network do worse than one trained from scratch?</p>
</aside>

Transfer is usually presented as free improvement. It depends on the source being broad and close enough to the target, and when it isn't, the old features can get in the way.

We tried three cases with the small digits and a small convolutional network. In each, the network was first trained on clean digits and then adapted to a new task with between 1 and 50 labels per class. In the first two cases the source contained all ten digits. The new task had the same digits with heavy noise, and in the second case with light and dark swapped as well. In the third, the source was the digits 0 to 4 and the new task was 5 to 9.

![Transfer in three situations](/images/deep-learning-fundamentals/20m-transfer-by-label-count.png)

With the noisy scanner, pretraining helps a lot when labels are scarce. At two labels per class, fine-tuning gets 61% and training from scratch gets 50%. At 30 per class the advantage is gone, because the new data can do the job alone.

In the other two cases, the pretrained start is worse than a random one at every size we tried. Inverting the images turns everything the network knows upside down. Used without any adaptation, it got 0.2% right, far below guessing. It had learned exactly the wrong associations, and fine-tuning with a small learning rate couldn't undo them in the time it had. With the new digits, five classes of tiny images were simply too narrow a source to teach general features.

Real pretrained models are trained on millions of varied images, so they rarely fail this badly. The effect still shows up when the domains are far apart. [One study](https://arxiv.org/abs/1902.07208) of medical scans found that ImageNet pretraining gave little benefit over small networks trained from scratch. Including a from-scratch run in your comparison costs little and shows you which case you're in.

## Choosing a strategy

Two questions settle most of it, namely how much labeled data you have and how similar it is to the source.

| | Similar to the source | Different from the source |
| --- | --- | --- |
| **Few labels** | frozen features with a new head | features from an earlier layer, or look for a closer source |
| **Many labels** | fine-tune everything | fine-tune everything, and compare with training from scratch |

"Few" depends on the problem, but below about 20 examples per class, fine-tuning all layers is risky.

When choosing between pretrained models, accuracy on the original benchmark is a decent guide. The data they were trained on counts for more. A model trained on satellite images will often beat a stronger general one on your satellite images. Check the license too, since some weights can't be used commercially.

## Forgetting

Fine-tuning optimizes the new task and nothing else. Whatever the network could do before is unprotected, and it fades. This is called **catastrophic forgetting**.

In our third case, the original network read the digits 0 to 4 perfectly. After fine-tuning on 5 to 9, we put the old head back on, and it still got 98%. That's a mild loss, thanks to a small learning rate and a short run. Longer training with larger steps does much more damage.

If you need both skills, the surest approach is to mix some of the old data into the new training. You can also penalize weights for moving away from their original values, or freeze the network and add small trainable parts next to it. That last approach has become popular for large models. [Low rank adaptation](/tutorials/llm-fundamentals/using-llms-in-applications/#low-rank-adaptation), or LoRA, trains a few small matrices and leaves the original weights alone, so you can keep one large model and a tiny file for every task.

## Foundation models

Pretraining used to mean a classifier trained on ImageNet. It now often means a much larger model trained on text, images or both, mostly without labels. Such models are called **foundation models**, because many applications are built on top of a single one.

With the largest ones, you may not need to train at all. A language model can be told what to do in its prompt, perhaps with a few examples. A model that connects images and text can classify pictures into categories you describe in words. The trade-offs in this chapter stay the same, though. The further your data is from what the model has seen, the more you gain by adapting it. [Method selection](/tutorials/llm-fundamentals/using-llms-in-applications/#method-selection) in LLM Fundamentals weighs prompting against fine-tuning for text.

## Key takeaways

- Early layers learn general features and late layers specific ones, so pretrained backbones can serve many tasks.
- Training a new head on frozen features is quick and hard to overfit. It's a baseline worth having every time.
- Fine-tune with a small learning rate for the backbone and a larger one for the head.
- Pretraining helps most with few labels and a related source. In two of our three tests the source was unsuitable and training from scratch did better.
- Fine-tuning erodes old abilities. Mixing in old data or training small added parts limits that.

Pretraining on labels still means that somebody labeled a million images once. The next chapter gets features from data that nobody has labeled at all.
