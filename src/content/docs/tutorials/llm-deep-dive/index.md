---
title: "LLM Deep Dive"
description: "How LLMs behave from a 27B dense model to a 1.6-trillion-parameter mixture of experts: efficient attention, long context, parallelism, FP8 and FP4 numerics, mixture of experts, LoRA, domain adaptation and serving, with every cost worked out."
head:
  - tag: title
    content: "LLM Deep Dive: Attention, Parallelism, MoE and Serving at Scale | Cook ML"
sidebar:
  order: 0
  label: "Overview"
lastUpdated: 2026-12-03
---

Training the 11-million-parameter [example story model](/tutorials/llm-fundamentals/#story-model) from LLM Fundamentals needs 176 MB of weights and optimizer state. The same recipe for a current 27-billion-parameter open model needs 430 GB, more than one of the newest 288 GB GPUs holds, and for a frontier mixture of experts with 1.6 trillion parameters it needs 25 TB. At that scale the parts explained in LLM Fundamentals start to behave differently. Prompts run to hundreds of thousands of tokens, one run spans thousands of accelerators, a mixture of experts runs 49 billion of its 1.6 trillion parameters per token, the target domain may be one the base model has barely seen, and every request has a latency target.

This tutorial follows those parts under these limits. Reinforcement learning is covered separately in [Training Tool-Using Agent With RL](/tutorials/rl-for-llm-agents/).

Each chapter takes one topic a level down, into its mechanism, its cost worked out to actual numbers, the ways it fails and the design decision it supports. Each mechanism is also placed among the choices current open models make, such as Gated DeltaNet layers mixed with full attention in Qwen3.8, compressed sparse attention in DeepSeek-V4, and interleaved local and global layers in Gemma 4.

Three current open-weight models make the costs concrete. The dense 27B shows the limits of one GPU, the small mixture of experts shows how total and active parameter counts come apart, and DeepSeek-V4-Pro shows what changes when a model spans many GPUs. Hardware numbers assume NVIDIA's GB300 NVL72 rack, the generation that current frontier models are trained and served on. Each of its 72 B300 GPUs has 288 GB of HBM3e at 8 TB/s and runs 2.5 quadrillion dense bf16 operations per second, 5 in FP8 and 15 in 4-bit NVFP4. All 72 GPUs share one NVLink domain at 900 GB/s each way per GPU, racks are joined at 100 GB/s per GPU, and every pair of GPUs shares a Grace CPU over a 900 GB/s NVLink-C2C link instead of PCIe. These figures come from [NVIDIA's rack specification](https://www.nvidia.com/en-us/data-center/gb300-nvl72/) divided by 72. Compute-bound estimates assume 40% of that peak unless a number is labelled "at peak". Plots are either exact calculations under stated assumptions or explicitly marked teaching schematics, not measured benchmark results.

<aside class="cm-model-card" id="scale-reference-models">
<p class="cm-model-title">Scale reference models</p>

These three decoders were all released with open weights in 2026, and their configurations and checkpoint shapes are published, so every number can be checked. Like the [example story model](/tutorials/llm-fundamentals/#story-model), they use pre-norm blocks with RMSNorm, rotary positions and SwiGLU. Beyond that they show where the field has moved. Most layers no longer run full softmax attention, and most large models are now mixtures of many small experts. The dense model is Alibaba's [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). The small mixture of experts is [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). The frontier model is DeepSeek's [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813). Whenever a chapter says "the 27B", "the 35B-A3B" or "DeepSeek-V4-Pro", it means one of these. Counts cover the language decoder only, without vision encoders or multi-token prediction heads.

| Part | 27B (dense) | 35B-A3B (MoE) | DeepSeek-V4-Pro (MoE) |
| --- | --- | --- | --- |
| Blocks | 64 | 40 | 61 |
| Width | 5,120 | 2,048 | 7,168 |
| Token mixing | 48 Gated DeltaNet layers, 16 full attention | 30 Gated DeltaNet layers, 10 full attention | Every layer: 128-token window plus compressed history (30 sparse layers pool 4 tokens, 31 layers pool 128) |
| Attention heads | 24 query heads, 4 key-value heads, width 256 | 16 query heads, 2 key-value heads, width 256 | 128 query heads of width 512 sharing one 512-wide key-value vector |
| Feed-forward | SwiGLU, width 17,408 | 256 experts of width 512, top-8, plus 1 shared | 384 experts of width 3,072, top-6, plus 1 shared |
| Vocabulary | 248,320, untied tables | 248,320, untied tables | 129,280, untied tables |
| Context | 262,144 tokens | 262,144 tokens | 1,048,576 tokens |
| Parameters | 26.90 billion | 34.66 billion, 3.45 billion active | 1,573 billion, 49.8 billion active |
| Weights in bf16 | 53.79 GB | 69.32 GB | 3.15 TB (893 GB as released in FP4 and FP8) |
| KV cache per token | 64 KiB, plus a fixed 147 MiB state per sequence | 20 KiB, plus a fixed 61 MiB state per sequence | 9.6 KiB, plus a fixed 7.6 MiB window per sequence |
| AdamW training state | 430 GB | 555 GB | 25.2 TB |

</aside>

![Memory for weights and training state](/images/llm-deep-dive/16-memory-ladder.png)

The 27B's bf16 weights fill only a fifth of one 288 GB GPU, which leaves room for a large cache, yet its 430 GB of training state already needs two. The 35B-A3B stores slightly more weights but computes with only 3.45 billion of them per token, about an eighth of the 27B's work. DeepSeek-V4-Pro's released checkpoint needs four GPUs just to be served, and its training state at 16 bytes per parameter would fill 88 GPUs, more than a whole rack, before a single activation is stored. The parallelism and numerics chapters are about closing that gap, and the attention chapters explain why its key-value cache is smaller per token than the 27B's despite being 58 times larger.

## Reading order and prerequisites

The chapters move from the model to the machines and then to the product. Efficient attention and long context come first, because the cost of attention is what limits context length and shapes everything about long documents. Parallelism and numerics follow. They cover how a model too large for one GPU is trained, how the work is split, and how low-precision arithmetic keeps a long run stable. Mixture of experts comes next, since it grows the parameter count without growing the cost per token and relies on the communication patterns introduced just before it. Efficient adaptation and domain adaptation turn a trained model into one that fits a specialized task. The serving chapter explains how to run the finished model for many users at once, and the benchmark chapter covers how to measure it.

The attention chapters build on [queries, keys and values](/tutorials/llm-fundamentals/attention-and-positional-information/#queries-keys-and-values) and the [KV cache](/tutorials/llm-fundamentals/inference-and-decoding/#the-key-value-cache). The training chapters use [AdamW](/tutorials/llm-fundamentals/pretraining-at-scale/#adamw) and [mixed precision](/tutorials/llm-fundamentals/pretraining-at-scale/#mixed-precision). The serving chapter starts from [prefill and decode](/tutorials/llm-fundamentals/inference-and-decoding/#prefill-and-decode-phases).

## Topics

| Chapter | What it covers |
|---|---|
| [Efficient Attention](/tutorials/llm-deep-dive/efficient-attention-mechanisms/) | Where attention's time and memory go, and how grouped and latent key-value heads, local and trained sparse attention, FlashAttention, and hybrid linear-attention and state space layers reduce them. |
| [Long Context](/tutorials/llm-deep-dive/long-context-and-document-models/) | How RoPE scaling and staged long-context training extend a model past its training length, and whether it actually uses evidence spread across a long document. |
| [Parallelism](/tutorials/llm-deep-dive/distributed-training-and-parallelism/) | How data, tensor, pipeline, context and expert parallelism and sharded optimizer state split one training run across thousands of GPUs, as in the Llama 3 and DeepSeek layouts. |
| [Numerics and Stability](/tutorials/llm-deep-dive/numerics-and-training-stability/) | How bf16, FP8 and microscaled 4-bit arithmetic, recomputation, QK-norm and other stabilizers, newer optimizers such as Muon, and checkpointing keep a long training run fast and on track. |
| [Mixture of Experts](/tutorials/llm-deep-dive/mixture-of-experts-at-scale/) | How a router sends each token to a few of many fine-grained experts, how the load is balanced with or without an auxiliary loss, and what expert parallelism costs. |
| [Efficient Adaptation](/tutorials/llm-deep-dive/parameter-efficient-adaptation/) | How adapters, LoRA and its variants, prefix tuning and quantized adaptation share one frozen base across many tasks. |
| [Domain Adaptation](/tutorials/llm-deep-dive/domain-adaptation-and-fine-tuning/) | How to diagnose what a model lacks in a new domain, and how continued pretraining, fine-tuning and evaluation over time fix it. |
| [Serving Systems](/tutorials/llm-deep-dive/inference-systems-at-scale/) | How rooflines, chunked prefill, prefill-decode disaggregation, prefix and offloaded caches, low-bit inference and speculative decoding serve large models within latency targets. |
| [Building LLM Benchmarks](/tutorials/llm-deep-dive/building-llm-benchmarks/) | How to design tasks, test a grader, compare paired runs and choose a benchmark for a real failure. |
| [Hands-On Projects](/tutorials/llm-deep-dive/hands-on-projects/) | Projects on GPU programming, parallel training, serving, adaptation and evaluation. |
