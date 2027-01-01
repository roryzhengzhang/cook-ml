---
title: "Regularization"
description: "Why huge networks generalize at all, and how data augmentation, dropout, weight decay, label smoothing, mixup and ensembles help."
sidebar:
  order: 5
  label: "Regularization"
lastUpdated: 2026-12-31
---

A network with more weights than training examples can memorize all of them, mistakes included. Classical advice would be to use a smaller model. Deep learning mostly does the opposite. It takes a model that's large enough to memorize and discourages it from doing so.

The tools for that come in three kinds. Some add information by making more training data out of what you have. Others make memorizing harder by adding noise. And a few work on the weights or the predictions directly. This chapter goes through them and compares them on the same small problem.

## Memorization

It's worth seeing how much capacity these models have, because it changes what an explanation of generalization has to account for.

[Zhang and colleagues](https://arxiv.org/abs/1611.03530) replaced the labels of a standard image dataset with random ones. The networks still reached a training error of zero. Since random labels contain nothing to learn, they must have memorized every example.

The same thing happens with our small digits. We trained a network with about 300,000 parameters on 1,000 images, once with true labels and once with random ones.

| Labels | Epochs to fit the training set | Training accuracy | Test accuracy |
| --- | --- | --- | --- |
| True | 14 | 100% | 98% |
| Random | 57 | 99.5% | 11% |

The architecture, the optimizer and the number of parameters were identical. So none of them alone can explain why the first network generalizes. What differs is the data. True labels were fitted four times as fast, which fits the view that gradient descent finds simple, shared patterns first and only then starts memorizing what's left.

This is also why [early stopping](/tutorials/machine-learning-basics/generalization/#hyperparameter-search) works, and why very large networks can do fine without much explicit regularization. Machine Learning Fundamentals touches on the related phenomenon of [double descent](/tutorials/machine-learning-basics/generalization/#ridge-regression).

## Data augmentation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/regularization/#data-augmentation" data-from="The changes have to keep the label true" data-to="no longer a 6.">When does a random change to an image do more harm than good?</p>
</aside>

More data beats any trick in this chapter, but collecting and labeling it is expensive. Often you know something the network doesn't, such as the fact that a cat moved slightly to the left is still a cat. **Data augmentation** teaches it that by changing the training images at random each time they're used.

![Changed copies of one digit](/images/deep-learning-fundamentals/20e-augmented-digits.png)

For photos, the usual set includes random crops, horizontal flips, color changes and erased patches. Speech gets background noise and changes of speed. Text is harder, since swapping a word can change the meaning.

The changes have to keep the label true. Flipping a photo of a dog is harmless. Turn a handwritten 6 upside down and it's no longer a 6. Medical images and street signs have similar traps, where left and right carry meaning.

Augmentation is applied to training data only. The validation set should look like what the model will meet in use. Some people average predictions over several changed copies of a test image, which is called **test-time augmentation**. It usually helps a little and multiplies the cost.

## Dropout

Units in a large network can come to depend on very specific partners, so that a feature only makes sense alongside three others. Such combinations tend to fit accidents of the training set. [Dropout](/tutorials/machine-learning-basics/neural-networks/#regularization) breaks them up by zeroing random units at every training step.

One way to think about it is as training an enormous family of smaller networks that share weights. Each step trains a random member of the family, and the full network at prediction time approximates the average of them all.

Dropout is most useful on wide fully connected layers, where the risk of memorizing is highest. Convolutional layers have far fewer weights and neighboring pixels repeat each other's information, so dropping single values does little there. Recent image networks often use **stochastic depth**, which skips entire residual blocks at random. Very large language models trained on huge datasets often use no dropout, since they see most of their data only once and hardly overfit.

## Weight decay

Large weights let a network change its output abruptly between neighboring inputs, which is what fitting noise requires. Weight decay pulls every weight toward zero a little at each step, as in [ridge regression](/tutorials/machine-learning-basics/generalization/#ridge-regression).

In networks with normalization layers the story changes. Doubling the weights in front of a normalization layer has no effect on its output, because the scale is divided out. So weight decay can't be limiting the function there. What it does is control the effective learning rate. The same step turns a short weight vector further than a long one, and decay keeps the vectors from growing until steps hardly matter.

Biases and normalization parameters are usually left out of weight decay. There are few of them, and pulling a scale toward zero has no good justification.

## Label smoothing and mixup

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/regularization/#label-smoothing-and-mixup" data-from="Cross entropy is never satisfied" data-to="even when every training example is already right.">Why does plain cross entropy push a network toward overconfidence?</p>
</aside>

Cross entropy is never satisfied with a correct answer. Pushing the probability of the right class from 99% to 99.9% still lowers the loss, so the weights keep growing even when every training example is already right. The result is a model that's confident about everything.

**Label smoothing** softens the target. With ten classes and a smoothing of 0.1, the right class gets 0.91 and each of the others 0.01. Now there's a best score to aim for, and overshooting it costs something.

**Mixup** blends pairs of examples. It takes 70% of one image and 30% of another and asks for the same mixture of labels. The blended images look strange, but they encourage the network to change its predictions gradually between examples. [The original paper](https://arxiv.org/abs/1710.09412) reports gains on images, speech and tables. A variant called CutMix pastes a rectangle from one image into another.

Both make the probabilities softer, and that isn't always what you want. If you need to know how sure the model is, check its [calibration](/tutorials/deep-learning-fundamentals/robustness-and-interpretability/#calibration) afterwards.

## Ensembles

Train the same network five times from different random starts and you'll get five models that agree on the easy examples and make different mistakes on the hard ones. Averaging their probabilities cancels some of those mistakes, for the same reason that [bagging](/tutorials/machine-learning-basics/trees-and-ensembles/#bagging) helps trees.

It's one of the most reliable ways to gain accuracy, and the cost is easy to state. Five models take five times the training and five times the work per prediction. One cheaper relative keeps a running average of the weights during training and uses that average for prediction. It's called an **exponential moving average**, or EMA, and it's standard for [diffusion models](/tutorials/deep-learning-fundamentals/diffusion-models/).

## A comparison

To see how these behave side by side, we trained a small convolutional network on only 200 digits and tested it on 797 others. Each dot below is one of 12 runs, each with its own random training set, and the diamond is their average.

![Seven ways to train on 200 images](/images/deep-learning-fundamentals/20e-regularizers-compared.png)

Every version fitted its 200 training images perfectly, so training accuracy tells us nothing here. Label smoothing came out ahead, with an average gain of 3 points. Dropout, mixup and augmentation each added about 2. Weight decay and the ensemble gained less than half a point, which is within the uncertainty of this test.

Look at the spread too. Without regularization, accuracy ranges from 90.5% to 95.9% depending on which 200 images were drawn. Comparing two methods with one run each would tell you almost nothing. We could only rank them because every method was tested on the same 12 training sets.

Please don't take the order as general advice. We set each strength by hand without tuning it. The digits are tiny, already centered and the right way up, which leaves little for augmentation to teach. On photographs, augmentation is usually the most valuable item on the list.

## Choosing a mix

Start with a model large enough to fit the training set. If it can't, regularization will only make things worse. Then look at the gap between training and validation.

For images, begin with augmentation, add weight decay, and try label smoothing or mixup if the gap is still wide. For small datasets of any kind, starting from a [pretrained model](/tutorials/deep-learning-fundamentals/transfer-learning/) usually helps more than everything above. The methods overlap, so stacking all of them at full strength tends to underfit. When you add one, loosen another.

## Key takeaways

- Large networks can memorize random labels, so their size alone doesn't explain why they generalize. The structure in real data matters.
- Augmentation adds knowledge about which changes leave the label alone. The wrong change teaches something false.
- Dropout suits wide fully connected layers. Weight decay acts mostly on the effective learning rate when normalization is present.
- Label smoothing and mixup stop the network from chasing ever greater confidence.
- Compare methods over several runs on the same training sets. The luck of the draw can be larger than the effect you're after.

The chapters so far supply the parts of a training run. The next one is about putting them together and working out what went wrong when it doesn't learn.
