---
title: "Hands-On Projects"
description: "Advanced projects on GPU programming, distributed training, serving, adaptation and evaluation of large language models."
sidebar:
  order: 10
  label: "Hands-On Projects"
lastUpdated: 2027-01-01
---

Much of the difficulty in large models comes from the hardware. Memory runs out, GPUs wait for each other, and a change that looks faster on paper turns out slower. You understand these limits much better after measuring them yourself.

Few people can practice on a thousand GPUs, so this chapter favors projects that teach the same ideas on a small scale. They assume you've already written and trained a small Transformer. If you haven't, start with the [projects in LLM Fundamentals](/tutorials/llm-fundamentals/hands-on-projects/). We checked everything here in January 2027.

## Where to start

| If you want to | Start with | Equipment |
| --- | --- | --- |
| Cover the whole stack in depth | [CS336 assignments](https://cs336.stanford.edu/) | Laptop at first, then rented GPUs |
| Learn GPU programming | [GPU Puzzles](https://github.com/srush/GPU-Puzzles) | Free Colab GPU |
| Understand parallel training | [LLM Training Puzzles](https://github.com/srush/LLM-Training-Puzzles) | Browser |
| Build a serving system | [tiny-llm](https://skyzh.github.io/tiny-llm/) | Mac with Apple silicon |

## The full stack

- **[CS336: Language Modeling from Scratch](https://cs336.stanford.edu/)** (classic, updated each year). Stanford's five assignments cover a complete Transformer, GPU performance and distributed training, scaling laws, data cleaning, and alignment with reinforcement learning. The [code and handouts](https://github.com/stanford-cs336) are public, and the lectures are on YouTube. Expect to write far more code than in most courses. The scaling assignment relies on a training service for Stanford students, so you may have to read that one rather than run it.
- **[The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)** (recent, reading). The team behind SmolLM3 describes how they planned and trained a model, including the experiments that failed. Read it before your first long run.

## GPUs and parallel training

These go with [Parallelism](/tutorials/llm-deep-dive/distributed-training-and-parallelism/) and [Numerics and Stability](/tutorials/llm-deep-dive/numerics-and-training-stability/).

- **[GPU Puzzles](https://github.com/srush/GPU-Puzzles)** (classic, Colab). You write small GPU programs in Python, and the notebook shows how your threads read and write memory. It takes a few hours and needs no CUDA experience.
- **[LLM Training Puzzles](https://github.com/srush/LLM-Training-Puzzles)** (classic, browser). The eight puzzles ask you to split a model across simulated GPUs without running out of memory or leaving them idle. It's the cheapest way to practice data, pipeline and sharded training.
- **[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)** (recent, pen and paper). Written by researchers at Google DeepMind, this online book teaches you to estimate the speed, memory and cost of a training run. It focuses on TPUs, with a chapter on GPUs, and includes problems to solve.
- **[Picotron](https://github.com/huggingface/picotron)** with the **[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)** (recent, several GPUs or a slow CPU run). Picotron implements data, tensor, pipeline and context parallelism in files of under 300 lines each, and a video series builds it step by step. The playbook explains the same techniques with measurements from real clusters.
- **[NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)** (recent, rented H100 GPUs for the official track). Contributors compete to train a GPT-2-sized model to a fixed loss as fast as possible. The record has dropped from 45 minutes to under 40 seconds on eight H100s. Its history explains each improvement, so it also works as a reading list on optimizers and architecture. Try to reproduce one older improvement before you look for a new one.

## Serving

Serving projects are easier to run at home than training ones, since a small model on one device already shows most of the effects described in [Serving Systems](/tutorials/llm-deep-dive/inference-systems-at-scale/).

- **[tiny-llm](https://skyzh.github.io/tiny-llm/)** (recent, Mac with Apple silicon). Over four weeks you write a server for a Qwen3 model. You start with basic matrix operations and add caching, quantized weights and batching, with tests to check each step.
- **[nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)** (recent, one NVIDIA GPU). This version of the vLLM engine has about 1,200 lines of Python, and its authors ran their benchmark on a laptop GPU with 8 GB of memory. Turn off prefix caching, measure the speed again, and explain the difference.
- **[Mini-SGLang](https://github.com/sgl-project/mini-sglang)** (recent, Linux with an NVIDIA GPU). It's larger, at about 5,000 lines, and adds features such as chunked prefill and overlap scheduling. Read it after nano-vLLM.

## Adaptation and evaluation

- **[Unsloth notebooks](https://github.com/unslothai/notebooks)** (recent, Colab). These are ready-made notebooks for fine-tuning current open models with [LoRA](/tutorials/llm-deep-dive/parameter-efficient-adaptation/) and quantized weights. Run one on your own data, and measure the result against the original model with a good prompt.
- **[LLM Evaluation Guidebook](https://github.com/huggingface/evaluation-guidebook)** (recent, reading). It collects practical advice from the team that ran the Open LLM Leaderboard, including how to write a test set and when to trust a model as a judge.
- **[Harbor](https://docs.harborframework.com/)** (recent, Docker and API access). You can use it to run agents on existing benchmarks such as Terminal-Bench, and to write tasks of your own. It's good practice for [Building LLM Benchmarks](/tutorials/llm-deep-dive/building-llm-benchmarks/), because you'll find out quickly whether your grader accepts a wrong solution.

## A project of your own

Take a number from this tutorial and test it on hardware you can reach. For example, calculate how much memory the KV cache of a small open model should need at several context lengths, then measure it. Explain any gap you find.

If you rent GPUs, get the code working on a small model first. Set a spending limit, save checkpoints often and shut the machine down when you finish, because an idle GPU costs as much as a busy one.
