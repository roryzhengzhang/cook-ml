---
title: "Hands-On Projects"
description: "Courses and projects for building, fine-tuning and using language models, from a laptop-sized GPT to a full chat model."
sidebar:
  order: 10
  label: "Hands-On Projects"
lastUpdated: 2027-01-01
---

A language model has many parts, and each one is easier to understand once you've built it. Writing a tokenizer or an attention layer forces you to settle details that an explanation can skip, such as the shape of every tensor and the position each prediction belongs to.

The [story model notebook](/tutorials/llm-fundamentals/notebook/) is the best first step, because it runs the ideas from this tutorial on one small model. This chapter covers where to go next, with well-known resources beside newer ones. We checked them all in January 2027.

## Where to start

| If you want to | Start with | Equipment and cost |
| --- | --- | --- |
| Write a small GPT in a day | [Train Your Own LLM From Scratch](https://github.com/angelos-p/llm-from-scratch) | Laptop, free |
| Build every part slowly and carefully | [Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch) | Laptop, free code and a paid book |
| Fine-tune an existing model | [smol course](https://huggingface.co/learn/smol-course) | Small GPU, free |
| Build an application | [LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp) | Laptop, about \$1 to \$5 for API calls |

## A model from scratch

- **[Train Your Own LLM From Scratch](https://github.com/angelos-p/llm-from-scratch)** (recent, laptop). In this workshop you write the tokenizer, the model, the training loop and the text generation yourself. The result has about 10 million parameters, close to the size of our story model, and trains in under an hour on a laptop.
- **[Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch)** (classic, laptop). Sebastian Raschka's notebooks go from text data to attention, a GPT, pretraining and instruction tuning, with exercises and solutions. They follow nearly the same order as the chapters here.
- **[nanochat](https://github.com/karpathy/nanochat)** (recent, rented GPUs). Andrej Karpathy's project covers tokenization, pretraining, fine-tuning, evaluation and a chat interface in one small codebase. Training a model with the ability of GPT-2 takes about two hours on eight H100 GPUs and costs about \$48. A much smaller run works on a laptop and lets you follow all the steps, though the model it produces is weak.
- **[MiniMind](https://github.com/jingyaogong/minimind)** (recent, one consumer GPU). This project trains a 64-million-parameter model and includes code for fine-tuning, LoRA, DPO and reinforcement learning. It fits a single gaming GPU, which makes it a practical choice between a laptop model and nanochat. The main documentation is in Chinese, with an [English version](https://github.com/jingyaogong/minimind/blob/master/README_en.md).

## Fine-tuning and reasoning

These projects start from a model that someone else has already pretrained. They go with [Post-Training](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/).

- **[Hugging Face LLM Course](https://huggingface.co/learn/llm-course)** (classic, Colab). It teaches the libraries that most open projects use, including Transformers, Datasets and Tokenizers. Take it first if you've never loaded a pretrained model.
- **[smol course](https://huggingface.co/learn/smol-course)** (recent, small GPU). You fine-tune small models with instruction data and with human preferences, then evaluate them. The units on those topics are finished. Later ones on reinforcement learning and synthetic data were still unreleased when we checked.
- **[Build a Reasoning Model (From Scratch)](https://github.com/rasbt/reasoning-from-scratch)** (recent, GPU for the training chapters). This follow-up to Raschka's first book adds reasoning to a pretrained model. It covers evaluation, better answers through extra computing at inference time, reinforcement learning with GRPO, and distillation.

## Applications and agents

You don't need to train anything for these. They use a finished model, as in [LLM Applications](/tutorials/llm-fundamentals/using-llms-in-applications/).

- **[LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp)** (updated every year, laptop). You build an assistant that answers questions from your own documents, then add search, tools, evaluation and monitoring. It ends with a project that other learners review.
- **[Build a minimal AI agent](https://minimal-agent.com/)** (recent, laptop and API access). The guide builds a working software engineering agent in about 60 lines of Python, without an agent library. Run an agent like this in a container, because it executes commands that a model wrote.
- **[Hugging Face Agents Course](https://huggingface.co/learn/agents-course)** (recent, browser). It covers tools, agent frameworks and a final project. Do the minimal agent first, and it will be easier to see what the frameworks add.

## Evaluation

- **[Inspect tutorial](https://inspect.aisi.org.uk/tutorial.html)** (recent, laptop and API access). Inspect is an open-source evaluation framework from the UK AI Security Institute. Its examples show how to combine a dataset, a model and a scorer, including cases where another model does the grading. Use it to practice [Evaluation and Safety](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/).

## A project of your own

Train a small model on text you know well, such as recipes, song titles or the documentation of a library you use. Familiar text makes it easier to see what the model has learned and where it's making things up.

Then change one part and compare the two models on the same held-out text. You could try a larger vocabulary, fewer attention heads or half the training data. Keep the training budget fixed, so that the difference comes from the change you made.
