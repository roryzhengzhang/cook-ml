---
title: "Machine Learning Fundamentals"
description: "The core ideas of a first machine learning course, explained in plain language with examples small enough to work by hand."
sidebar:
  order: 0
  label: "Overview"
lastUpdated: 2026-12-31
---

Some problems are hard to solve by writing down rules. Most of us can read a messy handwritten 7 at a glance, but it's surprisingly difficult to spell out how we do it. Machine learning takes another route and lets a program work out the pattern from past examples.

This tutorial covers the core ideas of a first machine learning course. It explains how a model learns from data, how to tell whether it learned anything useful, and how the common methods differ. That second question gets a lot of attention here, because a model can look great on the data it was trained on and still fail on anything new.

We start with a little probability, then make some simple predictions and see how to test them. From there we go through the classic methods, including linear models, decision trees and clustering, and look at when each one is a good choice. The last chapter is about neural networks, which are also where [Deep Learning Fundamentals](/tutorials/deep-learning-fundamentals/) and [LLM Fundamentals](/tutorials/llm-fundamentals/) pick up.

## Chapters

| Chapter | What it covers |
| --- | --- |
| [Probability and Statistics](/tutorials/machine-learning-basics/probability-and-statistics/) | The ideas about chance that the other chapters rely on, from averages and spread to sampling error |
| [Learning From Data](/tutorials/machine-learning-basics/learning-from-data/) | Making a first prediction from past examples, measuring how wrong it is, and testing it on data it has never seen |
| [Linear Regression](/tutorials/machine-learning-basics/linear-regression/) | Replacing a table of examples with a few weights, and reading what those weights say |
| [Generalization](/tutorials/machine-learning-basics/generalization/) | Why a model that fits its training data can still fail, and how to choose one that holds up |
| [Logistic Regression](/tutorials/machine-learning-basics/logistic-regression/) | Turning a score into a probability for yes-or-no questions, and for several categories |
| [Evaluation Metrics](/tutorials/machine-learning-basics/evaluation-metrics/) | Choosing a score that fits the decision, for classes, probabilities, amounts and ranked lists |
| [Evaluation in Practice](/tutorials/machine-learning-basics/evaluation-in-practice/) | Telling luck from progress, studying mistakes, and checking a model after launch |
| [Data Preparation](/tutorials/machine-learning-basics/data-preparation/) | Handling blanks, strange values, large categories and rare classes before training |
| [Naive Bayes](/tutorials/machine-learning-basics/naive-bayes/) | Describing what each class looks like, then working backward with Bayes' rule |
| [Support Vector Machines](/tutorials/machine-learning-basics/support-vector-machines/) | Picking the boundary with the widest gap, and bending it with kernels |
| [Trees and Ensembles](/tutorials/machine-learning-basics/trees-and-ensembles/) | Predicting with simple questions, and combining many trees into a stronger model |
| [Clustering](/tutorials/machine-learning-basics/clustering/) | Finding groups when nobody has made labels, and doubting the groups you find |
| [Dimensionality Reduction](/tutorials/machine-learning-basics/dimensionality-reduction/) | Squeezing many columns into a few, and what gets lost on the way |
| [Neural Networks](/tutorials/machine-learning-basics/neural-networks/) | Models that learn their own features, and how backpropagation trains them |
