---
title: "Hands-On Projects"
description: "Courses, competitions and projects for practicing machine learning, from first scikit-learn notebooks to a deployed model."
sidebar:
  order: 15
  label: "Hands-On Projects"
lastUpdated: 2027-01-01
---

You learn a lot about machine learning by working on a problem yourself. You have to choose the features, split the data and work out why a score looks too good, and those decisions are hard to practice by reading alone.

This chapter lists the projects we'd recommend after this tutorial. Some are classics that people have learned from for years, and others are recent. We checked each one in January 2027. Except for one book, everything here is free, and an ordinary laptop is enough for most of it.

## Where to start

Pick one row and finish it before you open another.

| If you want to | Start with | Time and equipment |
| --- | --- | --- |
| Practice the whole workflow with guidance | [scikit-learn course](https://inria.github.io/scikit-learn-mooc/) | A few weeks, laptop |
| Try a problem on your own | [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) on Kaggle | A weekend, browser |
| Understand an algorithm by writing it | [Homemade Machine Learning](https://github.com/trekhleb/homemade-machine-learning) | An evening per algorithm, laptop |
| Put a model into production | [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp) | About four months, laptop |

## Guided courses

These courses give you data, exercises and a way to check your answers.

- **[Machine learning in Python with scikit-learn](https://inria.github.io/scikit-learn-mooc/)** (classic, laptop). This free course from Inria is the closest match to this tutorial. Its notebooks cover pipelines, cross-validation, tuning, linear models and trees, and they ask you to question each modeling choice. It's a good way to practice [Generalization](/tutorials/machine-learning-basics/generalization/) and [Data Preparation](/tutorials/machine-learning-basics/data-preparation/).
- **[Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course)** (classic, browser). Google's course is split into short modules with interactive exercises. Each module stands alone, so you can use it to review one topic, such as thresholds and confusion matrices.
- **[Hands-On Machine Learning with Scikit-Learn and PyTorch](https://github.com/ageron/handson-mlp)** (recent edition of a classic, laptop or Colab). The book itself is paid, but all of its notebooks and exercise solutions are free. The earlier edition used TensorFlow, so choose this one if you plan to continue with PyTorch.

## Competitions

A competition gives you a real dataset and a score on data you can't see. It's good practice for [Evaluation in Practice](/tutorials/machine-learning-basics/evaluation-in-practice/), because your own validation score should predict the one you get after submitting.

- **[House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)** (classic, browser). You predict the sale prices of homes from a table with many columns, missing values and categories. Start with a simple baseline, then compare a [regularized linear model](/tutorials/machine-learning-basics/linear-regression/) with [boosted trees](/tutorials/machine-learning-basics/trees-and-ensembles/#gradient-boosting).
- **[Titanic](https://www.kaggle.com/competitions/titanic)** (classic, browser). This is a small classification problem for learning how Kaggle works. Ignore the perfect scores on its leaderboard. The passenger list is public, so anyone can look up the answers.
- **[Playground Series](https://www.kaggle.com/competitions?hostSegmentIdFilter=8)** (recent, browser). Kaggle runs these short competitions regularly, and most of them use tabular data. They're a good next step because the problem is new and there are fewer finished solutions to copy.

## Algorithms from scratch

Writing an algorithm in NumPy shows whether you understand each step. Once it works, compare its predictions with scikit-learn's on the same data.

- **[Homemade Machine Learning](https://github.com/trekhleb/homemade-machine-learning)** (classic, laptop). It explains the math behind several common methods, including linear regression, logistic regression and K-means, next to plain Python code and a notebook you can change. Try writing each one before you read the solution.

## From model to product

A model that works in a notebook still has to be tested, packaged and served to users. These two projects cover that part.

- **[Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)** (updated every year, laptop). You train regression, classification and tree models, then serve them through an API with Docker and Kubernetes. You can work through it at any time. If you join the group that starts each fall, you also get deadlines and project reviews from other learners.
- **[Made With ML](https://madewithml.com/)** (classic, laptop). It follows one project from the first design to a deployed system, including tests, experiment tracking and automated releases. It assumes you're comfortable with Python and the command line.

## A project of your own

After one guided project, choose a question you care about and find data for it. The [UCI Machine Learning Repository](https://archive.ics.uci.edu/) has hundreds of small datasets, and [DrivenData](https://www.drivendata.org/competitions/) runs competitions on social problems such as health and conservation.

Keep the first version small. Write down what decision the prediction will support, choose a metric that fits it, and build a baseline before any real model. Set a test set aside at the start and use it once at the end. A short report on where the model fails will teach you more than a slightly better score.
