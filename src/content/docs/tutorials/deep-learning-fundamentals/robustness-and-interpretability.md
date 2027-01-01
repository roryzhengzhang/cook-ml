---
title: "Robustness and Interpretability"
description: "When to trust a network: shortcuts, distribution shift, adversarial examples, calibration, uncertainty and methods that explain predictions."
sidebar:
  order: 18
  label: "Robustness and Interpretability"
lastUpdated: 2026-12-31
---

A network can score 98% on a test set and still be unfit for use. The test set comes from the same source as the training data, so it shares the same quirks. It can't show what happens in a different hospital, in the rain, or when someone is trying to fool the system.

It gets harder because networks fail quietly. They give a confident answer to any input, including ones that make no sense. This chapter covers the main ways in which a good test score misleads, what can be done about each, and how far the tools for looking inside a network can be trusted.

## Shortcuts

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/robustness-and-interpretability/#shortcuts" data-from="A network uses whatever predicts the label" data-to="whether or not it has anything to do with the task.">Why would a classifier rely on a mark in the corner of an image?</p>
</aside>

People assume that a network which solves a task has learned the task. Gradient descent makes no such promise. A network uses whatever predicts the label most easily in the training data, whether or not it has anything to do with the task. Such a feature is called a **shortcut**.

Real examples are easy to find. Classifiers for skin cancer have picked up on rulers, which doctors tend to place next to suspicious spots. Models that detect pneumonia have learned to recognize the hospital, because some hospitals had more sick patients. [Geirhos and colleagues](https://arxiv.org/abs/2004.07780) collect many more.

We built a small case. A network had to tell digits below 5 from the rest, and we set one corner pixel to bright for all digits from 5 up.

| Test images | Accuracy |
| --- | --- |
| Corner mark matches the label, as in training | 100% |
| Corner mark is random | 50% |
| Corner mark is reversed | 0.1% |

The network learned nothing but the corner. On a test set made in the same way, it looks perfect.

The only reliable protection is to test on data where the shortcut is broken. That may mean images from another hospital, pictures with unusual backgrounds, or examples edited so that only the irrelevant part changes. Results [broken down by group](/tutorials/machine-learning-basics/evaluation-in-practice/#performance-by-group) often show the problem before users do.

## Distribution shift

Even without a shortcut, the world moves away from the training data. Cameras are replaced, slang changes, and a new kind of customer arrives. [Evaluation in Practice](/tutorials/machine-learning-basics/evaluation-in-practice/#distribution-shift) covers how to notice this after launch. Networks add a difficulty of their own, since they're often most wrong where they're also confident.

Small corruptions are a common case. Blur, compression or fog that a person would barely notice can cost an image classifier many points. Broad [augmentation](/tutorials/deep-learning-fundamentals/regularization/#data-augmentation) helps with the kinds of change you thought of, and only partly with others. Training on more varied data is the most dependable remedy. [CLIP](/tutorials/deep-learning-fundamentals/self-supervised-learning/#images-and-text), for example, holds up noticeably better on sketches and unusual photos than classifiers trained on ImageNet alone.

## Adversarial examples

Random noise is one thing. Changes chosen to cause a mistake are another, and networks turn out to be astonishingly sensitive to them.

To find such a change, use the gradient in an unusual way. Training asks how the loss depends on the weights. An attacker asks how it depends on the input, and moves every pixel a little in the direction that makes the loss worse:

$$
x_{\text{adv}} = x + \varepsilon \cdot \text{sign}\big(\nabla_x L\big)
$$

This is the [fast gradient sign method](https://arxiv.org/abs/1412.6572). No pixel changes by more than $\varepsilon$, but thousands of small changes all push the same way, so together they can move the output a long way. Repeating it with smaller steps, and staying within the limit, gives a stronger attack known as **projected gradient descent**, or PGD.

```python
import torch
import torch.nn.functional as F

def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_()
    loss = F.cross_entropy(model(x), y)
    grad, = torch.autograd.grad(loss, x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()

torch.manual_seed(0)
model = torch.nn.Linear(64, 10)
x, y = torch.rand(100, 64), torch.randint(10, (100,))
before, after = F.cross_entropy(model(x), y), F.cross_entropy(model(fgsm(model, x, y, 0.05)), y)
print(after.item() > before.item())   # True
```

![Attacks on a digit classifier](/images/deep-learning-fundamentals/20r-adversarial-digits.png)

Our digit network gets 98.6% on clean images. If every pixel is changed by 0.15 at random, it still gets 96%. When the attacker picks the direction within the same limit, using 20 steps of PGD, accuracy falls to 17%. The pixels here run from 0 to 1, and these images are tiny, so the change is visible. On large photos, a change of less than 0.03 per pixel is often enough, and people can't see it.

Attacks also transfer. An image built to fool one network often fools another, so keeping the weights secret isn't a defense. People have made physical versions as well, such as stickers that cause a stop sign to be misread.

## Adversarial training

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/robustness-and-interpretability/#adversarial-training" data-from="Many proposed defenses only hide the gradient" data-to="broke most of them.">Why should you be skeptical of a new defense against adversarial examples?</p>
</aside>

The most dependable defense is to attack the network during training and have it learn the right answer on the altered images. This is **adversarial training**, [studied in depth](https://arxiv.org/abs/1706.06083) by Madry and colleagues.

In our test it raised accuracy under attack at 0.15 from 17% to 72%, and accuracy on clean images stayed the same. That second part isn't typical. On natural photos, adversarial training usually costs several points of clean accuracy. It also makes training several times slower, since each step includes an attack. And the protection is limited. At twice the strength used in training, accuracy was below 1%.

Many proposed defenses only hide the gradient, so simple attacks fail for lack of a direction. When researchers [adjusted their attacks](https://arxiv.org/abs/1802.00420), they broke most of them. A claimed defense should be tested by someone who knows how it works and is trying to beat it.

How much this matters depends on your application. For a spam filter or an identity check, somebody really will try. For a model that sorts your own photos, everyday shifts are a much bigger worry.

## Calibration

When a network says 90%, it should be right nine times out of ten. That property is [calibration](/tutorials/machine-learning-basics/evaluation-metrics/#calibration), and large networks often lack it. Cross entropy keeps rewarding higher confidence after the training examples are already right, so the probabilities drift toward 0 and 1.

We trained networks on very noisy digits. They were right 67% of the time and claimed 87% confidence on average.

![Calibration before and after scaling](/images/deep-learning-fundamentals/20r-calibration.png)

**Temperature scaling** is the simplest fix and often the best one. Divide all output scores by one number $T$ before the softmax, and choose $T$ to minimize the loss on validation data. Here the best values were around 2.7. Average confidence came down to 66%, and the typical gap between confidence and accuracy shrank from 0.20 to 0.02. Dividing all scores by the same number never changes which one is largest, so the predictions and the accuracy stay as they were. [Guo and colleagues](https://arxiv.org/abs/1706.04599) popularized the method.

The correction holds for data like the validation set. When the inputs shift, confidence usually becomes too high again.

## Uncertainty

Calibration fixes the average. You may also want to know when a particular input is outside the model's experience. Softmax probabilities are bad at this, because they always add up to 1 across the known classes. Show a digit classifier a photo of a shoe, and it will still pick a digit, sometimes with great confidence.

It helps to separate two kinds of uncertainty. Some comes from the data itself. A smudged digit may be a 1 or a 7, and more training won't settle it. The rest comes from a lack of training data near that input, and that kind could be reduced.

Disagreement between models is a signal for the second kind. In a **deep ensemble**, [several networks](https://arxiv.org/abs/1612.01474) with different random starts tend to agree where there was plenty of data and differ elsewhere. A cheaper approximation keeps dropout on at prediction time and looks at how much repeated answers vary.

Ensembles aren't a cure-all. In the noisy digit test, averaging five networks barely changed accuracy or calibration, because all five had overfitted the same 600 images in similar ways. They were overconfident together. Combining an ensemble with temperature scaling is common for that reason.

What you do with the number matters most. A system can hand uncertain cases to a person, and choosing that threshold is a [cost question](/tutorials/machine-learning-basics/evaluation-metrics/#threshold-selection) like any other.

## Saliency methods

When a network makes a surprising decision, you'd like to see what it was looking at. **Saliency methods** give each pixel a score for its influence on the output.

The simplest takes the gradient of the output with respect to the input. Pixels with large values are the ones where a small change would matter. In our shortcut example it gives the game away at once.

![Saliency and a shortcut](/images/deep-learning-fundamentals/20r-shortcut-saliency.png)

Averaged over the test images, the gradient at the corner pixel is about 16 times as large as at a typical other pixel. Nobody who saw this would trust the classifier.

On photos, raw gradients look noisy, and several refinements exist. [Grad-CAM](https://arxiv.org/abs/1610.02391) works on the last convolutional layer and produces a coarse heat map of the regions that count toward a class. [Integrated gradients](https://arxiv.org/abs/1703.01365) adds up gradients along a path from a blank image to the real one, which handles units that have saturated.

Treat all of them as hints. They show where the evidence lies, not what the network made of it. Highlighting an animal's head doesn't tell you whether the ears or the eyes mattered. Worse, some popular methods give nearly the same picture when the network's weights are [replaced by random ones](https://arxiv.org/abs/1810.03292), so they're mostly outlining edges in the image. Running that check on your own setup is easy and worth the time.

A more direct test is to change the input. Cover the region that's supposed to matter, and see whether the prediction changes.

## Looking inside

Explaining single predictions is different from understanding what a network has learned. For that, people study its internal representations.

**Probing** trains a small classifier on the activations of a layer to see whether some property can be read from them, such as the grammatical role of a word. Success shows that the information is there. It doesn't show that the network uses it. To find that out, you have to intervene, for instance by removing the information or swapping in activations from another input, and watch what changes.

**Mechanistic interpretability** tries to work out the actual algorithms inside a network, unit by unit. One obstacle is that single units often respond to several unrelated things. Recent work splits activations into a much larger set of sparse features that are easier to name. [Interpretability](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#interpretability) in LLM Fundamentals describes what this looks like for language models. It's a young field, and nobody can yet certify a large network by reading it.

## Before you rely on a model

None of these tools gives a guarantee, but together they catch a lot. Test on data from a different source than the training set. Break the results down by the groups you care about. Check calibration, and decide what should happen when confidence is low. Look at saliency for a few dozen predictions, right and wrong, and search for shortcuts. If someone might attack the system, have someone attack it first. Then keep watching after launch, because the data will change.

## Key takeaways

- Networks learn the easiest predictive feature, so a test set with the same flaw won't reveal it.
- Small changes chosen with the gradient can ruin accuracy where random changes of the same size hardly matter.
- Adversarial training helps within the strength it was trained for. Be skeptical of other defenses.
- Large networks are often overconfident. Temperature scaling corrects this on similar data without changing predictions.
- Saliency maps can expose shortcuts, and they can mislead. Confirm them by changing the input.
- Finding information inside a network doesn't prove that the network uses it.

That completes the tour, from a single folded line to networks that read, see and generate. [LLM Fundamentals](/tutorials/llm-fundamentals/) takes the transformer from here and follows it through pretraining, post-training and use. [Reinforcement Learning Fundamentals](/tutorials/rl-fundamentals/) puts networks in charge of decisions whose consequences arrive later.
