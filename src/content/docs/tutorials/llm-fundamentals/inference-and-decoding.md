---
title: "Inference"
description: "How greedy, beam, temperature, top-p and min-p decoding pick tokens, and how prefill, decode, the KV cache, batching, quantization and speculative decoding set serving speed."
sidebar:
  order: 7
  label: "Inference"
lastUpdated: 2026-12-03
---

When a chat assistant answers, it repeats two things for every token. The model scores every token in its vocabulary, and a decoding rule turns those scores into one chosen token. **Inference** means running a trained model this way to get output. The decoding rule decides what the text looks like. The cost depends on something else: the wait before the first word differs from the pace of the words after it, and reading memory, more than arithmetic, usually sets that pace.

## Greedy and beam search

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#greedy-and-beam-search" data-from="Beam search suits short tasks with one right answer" data-to="tends to be bland and repetitive">Why does beam search suit translation but hurt open-ended generation?</p>
</aside>

A **decoding strategy** determines how the model's scores become a sequence of tokens. At each step, [softmax](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax) turns the logits $z_i$ into a probability $p_i$ for every token in the vocabulary. A strategy can pick the best token at that step or compare several partial sequences before committing to one.

**Greedy decoding** always picks the single most likely token. It is fast and deterministic, so fixed logits and a fixed tie-breaking rule give the same choice. It can still walk into a dead end, because a strong first word may only allow weak continuations. **Beam search** keeps the $W$ best partial outputs at each step, where the beam width $W$ is a small number such as 4. It scores each by the product of its token probabilities, extends all of them by one token, and again keeps the best $W$.

The tree gives toy probabilities for the next sentence after “Lily heard a noise.” She has just gone up to the attic. The tree omits lower-ranked continuations. Greedy picks "A" at 0.5 over "The" at 0.4, then "cat" at 0.4, for a sequence probability of $0.5 \times 0.4 = 0.20$. Beam search with $W = 2$ keeps both "A" and "The", and after one more step "The cat" scores $0.4 \times 0.9 = 0.36$, so it wins by looking one step further.

![Greedy versus beam search](/images/llm-fundamentals/15g-greedy-versus-beam-search.png)

Multiplying probabilities always shrinks the score, so beam search favors short outputs. To compensate, implementations divide the log probability by a power of the length, which is called length normalization. Beam search suits short tasks with one right answer, such as translation and speech recognition, where the most probable output is usually the correct one. However, it hurts open-ended writing, because the highest probability text tends to be bland and repetitive. [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) documents this failure. It also costs $W$ times the compute and cache memory of a single sequence.

## Temperature sampling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#temperature-sampling" data-from="Temperature 0 is still not perfectly reproducible on GPUs" data-to="order of floating point additions">Why is temperature 0 not fully deterministic on GPUs?</p>
</aside>

**Sampling** draws the next token at random in proportion to its probability. The same prompt can therefore produce different continuations on different runs. **Temperature** $\tau$ controls how strongly the probability concentrates on the top tokens by dividing every logit by $\tau$ before the softmax:

$$
p_i = \frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}}.
$$

Here $z_i$ is the logit of token $i$, $\tau$ is a positive number, and the sum runs over every token in the vocabulary. At $\tau = 1$ the model's own distribution is used. Dividing by $\tau$ below 1 stretches the gaps between logits, so the leader gains. Dividing by $\tau$ above 1 squeezes them, so the tail gains. The order of tokens never changes, since dividing by a positive number keeps every comparison the same.

For the prompt "The attic was too", six candidate words have the logits in [the table](#table-token-logit). Each column is the softmax at one temperature.

| Token | Logit | $\tau = 0.5$ | $\tau = 1$ | $\tau = 2$ |
|---|---|---|---|---|
| dark | 3.0 | 0.635 | 0.420 | 0.290 |
| cold | 2.5 | 0.234 | 0.255 | 0.226 |
| dusty | 2.0 | 0.086 | 0.154 | 0.176 |
| small | 1.5 | 0.032 | 0.094 | 0.137 |
| quiet | 1.0 | 0.012 | 0.057 | 0.107 |
| bright | 0.0 | 0.002 | 0.021 | 0.065 |

Halving the temperature doubles every gap, so dark rises to 0.635 and bright almost disappears. Doubling it halves every gap, so bright is drawn three times as often as at $\tau = 1$. The ranking is the same in all three columns.

As $\tau$ approaches 0, the largest logit takes all the probability, so sampling becomes greedy decoding. Most serving APIs treat $\tau = 0$ as an instruction to return the most likely token rather than divide by zero. Temperature 0 is still not perfectly reproducible on GPUs, because two logits that tie to many decimal places can swap order when batch composition changes the order of floating point additions.

## Truncation sampling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#truncation-sampling" data-from="The rules differ in what they adapt to" data-to="never changes the ranking">How do top-k, top-p and min-p differ, and when does top-p fail?</p>
</aside>

Even a sensible distribution has a long tail of tokens the model rates as nearly impossible, and across the [example story model](/tutorials/llm-fundamentals/#story-model)'s vocabulary of 4,096 tokens those tiny probabilities add up. For example, if 4,000 junk tokens each hold 0.00005, together they hold 0.2, so one draw in five lands on junk. **Truncation** removes the unlikely tokens before drawing and then performs **renormalization**, dividing the survivors by their total so they add to 1 again.

**Top k sampling** keeps the $k$ most likely tokens, as used in [hierarchical story generation](https://arxiv.org/abs/1805.04833). **Top p sampling** keeps the smallest set of top tokens whose probabilities add to at least $p_{\text{top}}$. It is also called nucleus sampling, from [the same degeneration paper](https://arxiv.org/abs/1904.09751).

**Min p sampling** keeps every token whose probability is at least $p_{\min}$ times the leading token's probability ([min p paper](https://arxiv.org/abs/2407.01082)). On the attic distribution at $\tau = 1$, the three rules keep different sets. Top k with $k = 3$ keeps dark, cold and dusty, which together hold 0.829, and renormalizes them to 0.506, 0.307 and 0.186. Top p with $p_{\text{top}} = 0.9$ walks down the running totals 0.420, 0.674, 0.829 and 0.922, so it stops at small and keeps four tokens. Min p with $p_{\min} = 0.1$ sets a bar at $0.1 \times 0.420 = 0.042$. Quiet at 0.057 clears it and bright at 0.021 does not, so it keeps five.

![Truncation rules](/images/llm-fundamentals/15g-truncation-rules.png)

The rules differ in what they adapt to. Top k ignores the model's confidence, so $k = 3$ is too generous when one token is clearly right and too strict at the start of a sentence, where many words fit. Top p adapts by mass, but on a confident model it can admit junk. For instance, if the leader holds 0.80 and the remaining 0.20 is spread at 0.001 per token, reaching 0.95 requires about 150 junk tokens. Min p at 0.05 sets the bar at 0.04 in that case and admits none, which is why it suits the sharply peaked distributions of instruction-tuned models. Servers apply temperature first and truncation second. The order matters for top p and min p, because temperature changes the probabilities they compare, while top k is unaffected since temperature never changes the ranking.

## Repetition control, stopping and grammar masks

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#repetition-control-stopping-and-grammar-masks" data-from="forces output to follow a grammar" data-to="so the mask costs little per step">How does constrained decoding guarantee output that parses as valid JSON?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#repetition-control-stopping-and-grammar-masks" data-from="all penalties are blind to whether the repeat was correct" data-to="repeat by design">Why can repetition penalties hurt code generation?</p>
</aside>

A repeated phrase can make the model more likely to repeat it again. Repetition controls lower the logits of tokens that already appear in the generated text. Let $c_i$ be the number of times token $i$ has appeared. The **frequency penalty** subtracts $\lambda_{\text{freq}} c_i$ from its logit, so it grows with every repeat. The **presence penalty** subtracts a fixed $\lambda_{\text{pres}}$ once the token has appeared at all, however often. An older variant from [CTRL](https://arxiv.org/abs/1909.05858), the repetition penalty, divides a positive logit by a factor $\rho$ instead.

Suppose dark has already appeared twice in the attic example. A frequency penalty of 0.5 subtracts $0.5 \times 2 = 1.0$, leaving a logit of 2.0, so dark drops from 0.420 to 0.210 and cold now leads at 0.346. A presence penalty of 0.5 subtracts 0.5, giving 2.5 and a probability of 0.305, and it would stay there after a tenth repeat. However, all penalties are blind to whether the repeat was correct, so they damage code that must reuse variable names and structured formats whose brackets and keys repeat by design. Penalties act on the logits before temperature, so the full order is penalties, then temperature, then truncation, then the draw.

Generation also needs a reason to stop. The model can emit an end of sequence token, one of the special tokens from [Tokenization](/tutorials/llm-fundamentals/tokenization-and-embeddings/), which marks the text as complete. A **stop sequence** is a string that ends generation when it appears in the decoded text, such as the start of a new user turn. It is matched on text rather than tokens because one string can be split into tokens in several ways. **Max tokens** caps how many tokens a request may generate and is the backstop. A reply cut off by it is incomplete, so a well-built client checks which of the three ended the request.

**Constrained decoding** forces output to follow a grammar, a formal rule set that says which strings are valid, such as a schema listing the fields a JavaScript Object Notation (JSON) object must have. Before sampling each token, the server computes which tokens could still lead to a valid string and sets every other logit to minus infinity, so those tokens get probability 0. This step is called a **logit mask**. Here the schema requires `{"rating": <integer>}` and the text so far is `{"rating": `. The model's top four candidates are "five" at 0.40, "5" at 0.30, a quote mark at 0.20 and "4" at 0.10. Only the two digits are legal, so after masking and renormalizing "5" gets 0.75 and "4" gets 0.25. [Outlines](https://arxiv.org/abs/2307.09702) precomputes the allowed tokens for each grammar state so the mask costs little per step. An output cut short by max tokens can still be invalid JSON. In this example the model put most of its mass on illegal tokens, and a schema that fights the model's habits can lower quality, so putting the schema in the prompt as well usually helps.

For decoding settings, a reasonable starting point is temperature 0 for extraction and code, temperature 0.7 with top p 0.95 or min p 0.05 for chat, and a grammar mask whenever the output must parse. Changing one setting at a time and judging it on held-out prompts from the real workload shows which change helped.

## Prefill and decode phases

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#prefill-and-decode-phases" data-from="The two phases are limited by different parts of the GPU" data-to="how fast the GPU reads memory">Why is prefill compute bound but decode memory bandwidth bound?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#prefill-and-decode-phases" data-from="Time to first token, or TTFT, is the wait" data-to="reflects the pace of decoding">What are TTFT and TPOT, and which phase drives each?</p>
</aside>

Every decoding rule above starts from the model's scores, and producing those scores is where the time and money go. A model produces a reply in two phases that run at very different speeds. **Prefill** is the first phase, in which the model processes every prompt token in one parallel pass and produces the probabilities for the first output token. **Decode** is the second phase, in which the model produces one token per step, appends it, and runs again on just that new token. Decode cannot be parallelized across output positions, because token 5 of the answer is unknown until token 4 has been chosen.

The first phase sets the wait before the first token. The second sets the pace of the reply once it starts. **Time to first token**, or TTFT, is the wait from sending a request to seeing the first output token, so it covers queueing plus [prefill](/tutorials/llm-deep-dive/efficient-attention-mechanisms/#prefill-and-decode-bottlenecks). **Time per output token**, or TPOT, is the average gap between later tokens, so it reflects the pace of decoding. A reply of $m$ tokens therefore takes about

$$
\text{TTFT} + (m - 1) \times \text{TPOT}.
$$

The two phases are limited by different parts of the GPU. Prefill does a lot of arithmetic for every weight it reads, because each weight multiplies every prompt token, so its speed is set by how fast the GPU computes. Decode does little arithmetic per weight read, because each weight multiplies one new token, so its speed is set by how fast the GPU reads memory. The [memory bandwidth bound decoding](#memory-bandwidth-bound-decoding) section makes this precise.

From here on the numbers use one reference setup, a 7-billion-parameter model shaped like Llama 2 7B on one H100 GPU. Serving costs become visible at this size.

| Reference value | Symbol | 7B on one H100 |
|---|---|---|
| Parameters | $N$ | 6.74 billion |
| Layers | $L$ | 32 |
| Key value heads and their width | $h_{\text{kv}}$, $d_{\text{head}}$ | 32 heads of 128 (full multi-head attention) |
| Weights in [bf16](/tutorials/llm-fundamentals/pretraining-at-scale/#mixed-precision), 2 bytes each | | 13.5 GB |
| Context window | | 4,096 tokens |
| GPU memory | | 80 GB |
| Peak bf16 arithmetic | $F$ | $989 \times 10^{12}$ FLOPs per second |
| Memory bandwidth | $\beta$ | $3.35 \times 10^{12}$ bytes per second |

Prefill cost follows from the [FLOPs per token](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/#flops-per-token) rule. A forward pass costs about $2N$ FLOPs per token, so a 1,000-token prompt costs $2 \times 6.74 \times 10^9 \times 1{,}000 = 1.35 \times 10^{13}$ FLOPs. At 40% of $F$, the same utilization [Pretraining](/tutorials/llm-fundamentals/pretraining-at-scale/#the-compute-budget) assumes for training, prefill takes about 34 ms. TTFT therefore grows roughly in proportion to prompt length until attention's own cost becomes large. The time per decode token comes from memory reads instead, and the bandwidth section works it out.

## The key value cache

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#the-key-value-cache" data-from="Per token the cache stores a key and a value" data-to="or 0.5 MiB per token">How much KV cache does one token take in a 7B model?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#the-key-value-cache" data-from="with 8 key value heads instead would cut the cache" data-to="most recent models use grouped query attention">Why does grouped query attention let one GPU serve more users?</p>
</aside>

[Attention](/tutorials/llm-fundamentals/attention-and-positional-information/#quadratic-cost-and-the-key-value-cache) showed why the keys and values of earlier tokens never change during generation. The **key value cache**, or KV cache, stores them for every layer so each decode step computes keys and values for the new token only. Without it, every step would recompute them for the whole prefix. The question for serving is how much memory the cache takes.

Per token the cache stores a key and a value (the factor 2) in each of $L$ layers, for $h_{\text{kv}}$ key value heads of width $d_{\text{head}}$, at $s$ bytes per number:

$$
\text{cache bytes per token} = 2 \times L \times h_{\text{kv}} \times d_{\text{head}} \times s.
$$

For the 7B in bf16 that is $2 \times 32 \times 32 \times 128 \times 2 = 524{,}288$ bytes, or 0.5 MiB per token. A KiB is $2^{10}$ bytes and a MiB is $2^{20}$ bytes, while MB means $10^6$ bytes and GB means $10^9$ bytes. A full 4,096-token sequence therefore holds 2 GiB of cache, which is 2.15 GB.

The memory budget follows directly. The GPU's 80 GB minus 13.5 GB of weights leaves 66.5 GB, and dividing by 2.15 GB per full-length sequence gives room for 30 users at once. Real servers keep some memory free for temporary working buffers, so the practical number is lower. Seven full-length sequences already hold more cache than the model has weights, which is why the cache, not the weights, decides how many users one GPU can serve.

The 7B keeps a key and value head for each of its 32 query heads. [Head sharing](/tutorials/llm-fundamentals/attention-and-positional-information/#head-sharing) with 8 key value heads instead would cut the cache per token by a factor of 4, so four times as many sequences would fit. That saving is why most recent models use grouped query attention.

## Memory bandwidth bound decoding

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#memory-bandwidth-bound-decoding" data-from="Decode at batch 1 reads every weight once" data-to="about 250 tokens per second">What limits batch-1 decode speed for a 7B model on an H100?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#batching" data-from="A batch is a group of sequences the GPU advances together" data-to="number of users that fit">Why does batching raise decode throughput almost for free, and when does it stop?</p>
</aside>

A GPU can do arithmetic far faster than it can fetch the numbers that arithmetic needs. **Memory bandwidth** $\beta$ is how many bytes per second can move from the GPU's main memory, called high bandwidth memory or HBM, to its compute units. **Arithmetic intensity** is the number of FLOPs a computation performs per byte it moves.

A computation is **memory bandwidth bound** when its intensity is too low to keep the compute units busy, so its speed is set by $\beta$. It is compute bound when the reverse holds, and then its speed is set by peak compute $F$. The dividing line is the **ridge point**, the intensity at which both limits take the same time. For the H100 it is $F/\beta = 989 \times 10^{12} / 3.35 \times 10^{12} = 295$ FLOPs per byte. [The figure](#fig-roofline-model), from [Inference Systems at Scale](/tutorials/llm-deep-dive/inference-systems-at-scale/#the-roofline-model), draws both limits as a roof.

![Roofline model](/images/llm-deep-dive/16h-roofline-model.png)

Decode at batch 1 reads every weight once to produce one token. Each weight is 2 bytes and contributes 2 FLOPs, one multiply and one add, so the intensity is 1 FLOP per byte, about 300 times below the ridge. The step time is then at least the time to read the weights:

$$
13.5 \text{ GB} / 3.35 \text{ TB/s} = 4.0 \text{ ms},
$$

so one sequence gets at most about 250 tokens per second. By contrast, prefill of a 1,000-token prompt reuses each weight read for 1,000 tokens, which gives about 1,000 FLOPs per byte. That is above the ridge, which is why the prefill section priced prefill by its FLOPs.

The two phases now combine. A 200-token reply to the 1,000-token prompt takes at least $34 + 199 \times 4.0 \approx 830$ ms, and decode is 96% of it. The same reasoning points to the two ways of making generation cheaper. One is to make each weight read serve more tokens, which is what batching and speculative decoding do. The other is to read fewer bytes per token, which is what quantization does.

<details class="cm-collapse" id="kernel-launch-overhead">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Why small models miss their bandwidth floor: kernel launches and CUDA graphs</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

A **kernel** is one program the GPU runs, such as a single matrix multiplication or one normalization. The CPU launches each kernel, and a launch from Python costs a few microseconds before the GPU does any work. A decode step runs the normalizations, projections, attention and feed-forward network of every block as separate kernels, so a step needs hundreds of launches.

For the 7B, most kernels run longer than a launch takes, so the CPU stays ahead of the GPU and the launch cost mostly hides behind the 4.0 ms of weight reads. The [example story model](/tutorials/llm-fundamentals/#story-model) is different. Its 22.0 MB of weights take only 6.6 µs to read, so each kernel finishes before the next one can be launched, and the step time is set by launch overhead rather than by bytes. A **CUDA graph** records the whole step's kernels once and replays them with a single launch, which removes most of that overhead. Serving engines capture decode steps this way. Fixed costs such as sampling the token and handing it back to the CPU remain, and for a model this small they are still far larger than the bandwidth floor.

</details>

### Batching

A **batch** is a group of sequences the GPU advances together in one step. Every sequence in the batch multiplies its own new token by the same weights, so one read of the weights now serves $b$ tokens and the intensity rises to about $b$ FLOPs per byte. **Throughput**, the total tokens per second across all users, therefore grows almost linearly with batch size while the weight read still dominates the step time.

With short contexts the cache adds little, and the gain is close to free. At $b = 64$ the step still takes one 4.0 ms weight read, and the arithmetic needs only 0.87 ms at full peak (about 2.2 ms at the 40% used for prefill), which runs while the weights stream in. Throughput rises 64 times, to about 15,900 tokens per second, while each user's TPOT stays the same. The weights alone would turn compute bound only near a batch of 295, the ridge.

Long contexts change this because every sequence's cache must also be read every step, and that read is not shared. With 16 sequences at 4,096 tokens each, the caches add 34.4 GB to the 13.5 GB of weights. A step then takes 14.3 ms, 72% of the bytes read are cache, and throughput is only about 4.5 times the batch-1 rate for 16 times the users. Shrinking the cache per token, through grouped query attention or an 8-bit cache (see [Quantization](#quantization)), therefore raises serving throughput as well as the number of users that fit. [Cache reads](/tutorials/llm-deep-dive/inference-systems-at-scale/#cache-reads) works out where this ceiling sits.

## Continuous batching and paged attention

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#continuous-batching-and-paged-attention" data-from="Under static batching, requests run as a group" data-to="nearly every slot step produces a token">How does continuous batching improve on static batching?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#continuous-batching-and-paged-attention" data-from="Continuous batching creates a memory problem" data-to="2 MiB instead of nearly 2 GiB">What problem does PagedAttention solve, and how?</p>
</aside>

Under static batching, requests run as a group until the longest reply finishes. When a shorter request stops, its slot stays idle for the rest of the batch. For example, four requests that generate 20, 50, 100 and 400 tokens hold their slots for 400 steps, so only 36% of the slot steps produce a token. **Continuous batching** rebuilds the batch at every decode step, so a finished request leaves immediately and a waiting request takes its slot at the next step. The [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) serving system introduced it. With a queue of waiting requests, nearly every slot step produces a token.

A newcomer's prompt is prefilled in the step it joins, alongside the single new tokens of the other requests. A long prompt would make that one step much longer and stall every other stream. **Chunked prefill** splits a long prompt into pieces and runs one piece per step, which trades a slightly later first token for the newcomer against smooth TPOT for everyone else. [Inference Systems at Scale](/tutorials/llm-deep-dive/inference-systems-at-scale/#chunked-prefill) shows how servers size those pieces.

Continuous batching creates a memory problem, because requests now start and stop at random times and their caches grow by unpredictable amounts. Reserving each request's maximum length up front wastes the unused part. On the 7B, a request that may run to the full 4,096-token window reserves 2 GiB. If it stops at 140 tokens it used only 70 MiB. Freed reservations of different sizes also leave gaps that no new request fits into, which is called **fragmentation**.

**PagedAttention** stores the cache in [fixed-size blocks](/tutorials/llm-deep-dive/inference-systems-at-scale/#paged-memory) of $B$ tokens placed anywhere in memory, usually with $B = 16$. It was introduced with the vLLM server in [Efficient Memory Management for LLM Serving](https://arxiv.org/abs/2309.06180). Each request keeps a **block table**, a short list that maps its first, second and third blocks to physical block numbers, and the attention kernel follows that list. A request claims a new block only when its last one is full, so its waste is at most $B - 1$ slots. The 140-token request above needs $\lceil 140/16 \rceil = 9$ blocks, where $\lceil \cdot \rceil$ means rounding up, so it wastes 4 slots, 2 MiB instead of nearly 2 GiB.

<details class="cm-steps not-content" data-anim="15g-paged-block-table">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Paged KV cache</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">Three requests, A, B and C, share a key-value cache of 10 blocks that hold 4 tokens each. A block table hands each request a block only when it needs one, and the example follows it as requests grow, finish and free their blocks.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>The cache is split into fixed-size blocks of 4 token slots. Nothing is reserved in advance, and the free list hands out blocks in whatever order they happen to be free.</p><img src="/images/steps/15g-paged-block-table/step-01.png" alt="Step 1 of 9: The cache is split into fixed-size blocks of 4 token slots. Nothing is reserved in advance, and the free list hands out blocks in whatever order they happen to be free." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>Request A arrives with a 6-token prompt. It needs ceil(6 / 4) = 2 blocks and gets physical blocks 3 and 7, which are not next to each other. Its block table records the mapping.</p><img src="/images/steps/15g-paged-block-table/step-02.png" alt="Step 2 of 9: Request A arrives with a 6-token prompt. It needs ceil(6 / 4) = 2 blocks and gets physical blocks 3 and 7, which are not next to each other. Its block table records the mapping." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>Request B arrives with a 3-token prompt and takes block 1. One slot sits empty, which is the only waste a request can have: the unfilled part of its last block.</p><img src="/images/steps/15g-paged-block-table/step-03.png" alt="Step 3 of 9: Request B arrives with a 3-token prompt and takes block 1. One slot sits empty, which is the only waste a request can have: the unfilled part of its last block." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>Decode step 1: both requests write one more key and value. A fills a third slot of block 7 and B fills block 1. No new blocks were needed.</p><img src="/images/steps/15g-paged-block-table/step-04.png" alt="Step 4 of 9: Decode step 1: both requests write one more key and value. A fills a third slot of block 7 and B fills block 1. No new blocks were needed." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>Decode step 2: A fills block 7. B has 5 tokens, its last block is full, so it claims block 8 from the free list.</p><img src="/images/steps/15g-paged-block-table/step-05.png" alt="Step 5 of 9: Decode step 2: A fills block 7. B has 5 tokens, its last block is full, so it claims block 8 from the free list." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 6</span>Decode step 3: A reaches 9 tokens and claims block 0. B reaches 6 tokens and samples its end token.</p><img src="/images/steps/15g-paged-block-table/step-06.png" alt="Step 6 of 9: Decode step 3: A reaches 9 tokens and claims block 0. B reaches 6 tokens and samples its end token." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 7</span>B is finished, so blocks 1 and 8 go straight back to the free list. Continuous batching can admit a new request at the very next step instead of waiting for A.</p><img src="/images/steps/15g-paged-block-table/step-07.png" alt="Step 7 of 9: B is finished, so blocks 1 and 8 go straight back to the free list. Continuous batching can admit a new request at the very next step instead of waiting for A." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 8</span>Request C arrives with a 7-token prompt and takes blocks 1 and 8, the ones B just released. A request can waste at most 3 slots, the unfilled end of its last block, so here A wastes 3 slots and C wastes 1.</p><img src="/images/steps/15g-paged-block-table/step-08.png" alt="Step 8 of 9: Request C arrives with a 7-token prompt and takes blocks 1 and 8, the ones B just released. A request can waste at most 3 slots, the unfilled end of its last block, so here A wastes 3 slots and C wastes 1." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 9</span>Reserving the maximum length up front, say 16 tokens per request, would claim 4 contiguous blocks each, so had A, B and C all been active together they would need 12 blocks and C would wait.</p><img src="/images/steps/15g-paged-block-table/step-09.png" alt="Step 9 of 9: Reserving the maximum length up front, say 16 tokens per request, would claim 4 contiguous blocks each, so had A, B and C all been active together they would need 12 blocks and C would wait." loading="lazy" decoding="async"></li>
</ol>
<div class="cm-steps-notes">
<p>Any free block can serve any request, because the attention kernel finds a request's keys and values by following its block table rather than by their place in memory. When request B finishes in the step-by-step figure, its blocks return to the free list and request C takes them at the next step, even though they sit far apart. Fragmentation cannot arise, since requests grow one block at a time and any free block fits that need. The only waste left is the unfilled end of each request's last block. With 16-token blocks that is at most 15 token slots per request, a small fraction of what a maximum-length reservation wastes. The price is a table lookup inside the attention kernel. Smaller blocks would waste even less but make the tables longer and each memory read smaller, and 16 tokens is a common middle ground. This example shrinks the blocks to 4 tokens so each slot is visible.</p>
</div>
</details>

When memory still runs out, the scheduler uses **preemption**: it pauses a running request and frees its blocks so others can continue, then recomputes or reloads that request's cache when room returns. Blocks also make sharing cheap, since two requests with the same system prompt can point their tables at the same physical blocks. Keeping those blocks after a request ends, so later requests skip recomputing the shared prefix, is called [prefix caching](/tutorials/llm-deep-dive/inference-systems-at-scale/#prefix-caching).

## Quantization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#quantization" data-from="What gets quantized decides which phase speeds up" data-to="gains almost nothing">Why does weight-only int4 speed up decode but not prefill?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#quantization" data-from="An outlier is one value far larger than the rest" data-to="Outliers are a main reason naive rounding loses accuracy">Why do outliers make low-bit quantization hard?</p>
</aside>

At small batch, the GPU spends most of each decode step fetching weights, so making each weight smaller means fewer bytes to move. **Quantization** stores values with fewer bits and keeps a scale for each group of values to recover approximate numbers during computation. Common formats are int8 (8-bit integers, one byte) and int4 (4-bit integers, half a byte). Because decode at small batch is memory bandwidth bound, fewer bytes per weight make it faster almost in proportion.

| 7B weight format | Weight bytes | Batch-1 decode floor | Full 4,096-token sequences that fit |
|---|---|---|---|
| bf16 | 13.5 GB | 4.0 ms | 30 |
| int8 | 6.7 GB | 2.0 ms | 34 |
| int4, one 16-bit scale per 128 weights | 3.5 GB | 1.0 ms | 35 |

Int4 roughly quadruples the batch-1 ceiling, from about 250 to about 1,000 tokens per second, before the extra work of converting back to floating point. However, it frees little room for users, because the cache, not the weights, fills the memory.

What gets quantized decides which phase speeds up. **Weight-only quantization**, written W8A16 or W4A16 for 8- or 4-bit weights with 16-bit activations, converts the weights back to bf16 inside each matrix multiplication. It cuts the bytes that bound decode, but the arithmetic still runs at bf16 speed, so compute-bound prefill gains almost nothing. By contrast, quantizing both weights and activations to 8 bits, written W8A8 and often done in the 8-bit floating point format FP8, runs the multiplication itself on 8-bit units at twice the bf16 rate on an H100, so it speeds up prefill as well. Activations are harder to quantize than weights, for the outlier reason below, and [Quantization Formats](/tutorials/llm-deep-dive/inference-systems-at-scale/#quantization-formats) compares the formats on the roofline.

In this example the four weights 0.12, −0.40, 0.05 and 0.31 are quantized as one group to int4 with integer levels −7 to 7. The scale is the largest magnitude divided by 7, which is $0.40/7 = 0.0571$. The stored integers are then 2, −7, 1 and 5. They convert back to 0.114, −0.400, 0.057 and 0.286, an error of at most 0.024. An **outlier** is one value far larger than the rest. If 0.31 is replaced by an outlier of 4.0, the scale becomes $4.0/7 = 0.571$. Then 0.12 and 0.05 both round to 0, so those weights vanish. Outliers are a main reason naive rounding loses accuracy. [GPTQ](https://arxiv.org/abs/2210.17323) adjusts the remaining weights to compensate for each rounding error, and [AWQ](https://arxiv.org/abs/2306.00978) protects the weights that multiply large activations. Both keep int4 quality close to bf16 on many tasks.

**KV cache quantization** applies the same idea to the cache. Storing keys and values in 8 bits halves the 7B's cache to 0.25 MiB per token, so 61 full-length sequences fit instead of 30. It also halves the cache reads that limited long-context batching. The risk is highest on tasks where small errors compound. Long chains of arithmetic, code, rare languages and very long contexts usually degrade before short chat does. [Perplexity](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#perplexity) often moves by under 1% and hides those losses, so only tests on the target tasks show whether a quantized model holds up.

## Speculative decoding

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#speculative-decoding" data-from="A small draft model proposes" data-to="ones it proposes too rarely">How does speculative decoding speed up generation without changing the output distribution?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#expected-tokens-per-round" data-from="However, the gain shrinks at large batch sizes" data-to="gives only 1.94 tokens per round">When does speculative decoding stop paying off?</p>
</aside>

**Speculative decoding** checks several proposed tokens in a single pass of the large model, so each read of its weights yields more than one token. An acceptance rule preserves the large model's output distribution exactly. It comes from [Leviathan et al.](https://arxiv.org/abs/2211.17192) and [Chen et al.](https://arxiv.org/abs/2302.01318).

A small **draft model** proposes $\gamma$ tokens one at a time. Then the large **target model**, the one whose output we want, scores the $\gamma$ drafts in one forward pass, which also gives its distribution for the position after them. That pass costs about the same as producing one token, because decode's step time goes to reading the weights, and a few extra tokens barely raise the arithmetic.

Each drafted token $x$ is accepted with probability $\min(1, p(x)/q(x))$, where $q(x)$ is the draft model's probability for it and $p(x)$ is the target's. In practice a uniform draw $u$ between 0 and 1 is compared with that ratio, and the token is accepted if $u \le p(x)/q(x)$. At the first rejection the target draws a replacement from the leftover distribution $\max(0, p(x) - q(x))$ after rescaling it to sum to 1. Every later draft is discarded. Together the two steps give back exactly the target's distribution: accepting with $p/q$ trims the tokens the draft proposes too often, and resampling from $p - q$ tops up the ones it proposes too rarely. If all $\gamma$ drafts pass, the target's pass already holds the distribution for the next position, so one bonus token comes free. The drafts can also come from extra heads on the target model itself instead of a separate model, and [Inference Systems at Scale](/tutorials/llm-deep-dive/inference-systems-at-scale/#speculative-decoding) compares those variants.

<details class="cm-steps not-content" data-anim="15g-speculative-accept-reject">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Speculative decoding</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">After &quot;The attic was&quot;, a small draft model guesses four tokens ahead and the large target model checks them in one pass. Each guess is kept or rejected by comparing the two models' probabilities, and the example counts how many tokens a round yields on average.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>The draft model runs 4 cheap steps and proposes &quot;too dark to see&quot;, recording its own probability q for each guess.</p><img src="/images/steps/15g-speculative-accept-reject/step-02.png" alt="Step 1 of 6: The draft model runs 4 cheap steps and proposes &quot;too dark to see&quot;, recording its own probability q for each guess." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>The target model scores all 4 positions in one pass. For &quot;too&quot; the target likes it more than the draft did, since p = 0.60 is above q = 0.50, so it is accepted with probability 1.</p><img src="/images/steps/15g-speculative-accept-reject/step-03.png" alt="Step 2 of 6: The target model scores all 4 positions in one pass. For &quot;too&quot; the target likes it more than the draft did, since p = 0.60 is above q = 0.50, so it is accepted with probability 1." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>For &quot;dark&quot; the draft was overconfident: p / q = 0.42 / 0.60 = 0.70. The uniform draw u = 0.35 is below 0.70, so &quot;dark&quot; is accepted.</p><img src="/images/steps/15g-speculative-accept-reject/step-04.png" alt="Step 3 of 6: For &quot;dark&quot; the draft was overconfident: p / q = 0.42 / 0.60 = 0.70. The uniform draw u = 0.35 is below 0.70, so &quot;dark&quot; is accepted." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>For &quot;to&quot; the ratio is 0.30 / 0.50 = 0.60 and the draw u = 0.81 is above it, so &quot;to&quot; is rejected. Everything after the first rejection, here &quot;see&quot;, is thrown away.</p><img src="/images/steps/15g-speculative-accept-reject/step-05.png" alt="Step 4 of 6: For &quot;to&quot; the ratio is 0.30 / 0.50 = 0.60 and the draw u = 0.81 is above it, so &quot;to&quot; is rejected. Everything after the first rejection, here &quot;see&quot;, is thrown away." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>At the rejected position the target samples a replacement from max(0, p - q), rescaled. Here only &quot;and&quot; (0.40 - 0.25) and &quot;today&quot; (0.20 - 0.15) have positive leftovers, giving 0.75 and 0.25.</p><img src="/images/steps/15g-speculative-accept-reject/step-06.png" alt="Step 5 of 6: At the rejected position the target samples a replacement from max(0, p - q), rescaled. Here only &quot;and&quot; (0.40 - 0.25) and &quot;today&quot; (0.20 - 0.15) have positive leftovers, giving 0.75 and 0.25." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-phase">With acceptance 0.8 and four drafts a round emits 3.36 tokens on average</p><p class="cm-step-text"><span class="cm-step-num">Step 6</span>The bars add up to 1 + 0.8 + 0.64 + 0.512 + 0.410 = (1 - 0.8<sup>5</sup>) / (1 - 0.8) = 3.36 tokens per target pass, against exactly 1 without speculation.</p><img src="/images/steps/15g-speculative-accept-reject/step-07.png" alt="Step 6 of 6: The bars add up to 1 + 0.8 + 0.64 + 0.512 + 0.410 = (1 - 0.8^5) / (1 - 0.8) = 3.36 tokens per target pass, against exactly 1 without speculation." loading="lazy" decoding="async"></li>
</ol>
</details>

<details class="cm-collapse">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><h3 class="cm-collapse-title" id="why-the-output-distribution-is-unchanged">Why the output distribution is unchanged</h3></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

This accept and resample rule is a form of **rejection sampling**, drawing from one distribution by proposing from another and rejecting some proposals. For example, at one position with three tokens the target gives dark 0.5, cold 0.3 and dusty 0.2, and the draft gives 0.7, 0.2 and 0.1. Dark is drafted with probability 0.7 and accepted with probability $0.5/0.7 = 0.714$, so it is emitted with probability $0.7 \times 0.714 = 0.5$. Cold and dusty are always accepted when drafted, since the target likes them more. A rejection happens with total probability $0.7 \times 0.286 = 0.2$. The leftover distribution is $(0, 0.1, 0.1)$, which rescales to cold 0.5 and dusty 0.5. So cold appears with probability $0.2 + 0.2 \times 0.5 = 0.3$ and dusty with $0.1 + 0.2 \times 0.5 = 0.2$, exactly the target's numbers. Exact speculative sampling preserves the target model's output distribution. Two runs can still draw different sequences, just as two runs of the ordinary target sampler can.

</details>

### Expected tokens per round

The **acceptance rate** $\alpha$ is the chance one drafted token survives. Token $j$ of a round appears only if the $j - 1$ drafts before it all passed, so the chances of emitting tokens 1 through $\gamma + 1$ are $1, \alpha, \alpha^2, \ldots, \alpha^\gamma$. Their sum is the expected number of tokens per round:

$$
\frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}.
$$

With $\alpha = 0.8$ and $\gamma = 4$ that is 3.36 tokens per target pass, the sum the walkthrough's last step adds up. If the draft costs a tenth of the target per token, a round costs $1 + 4 \times 0.1 = 1.4$ target steps for 3.36 tokens, about a 2.4 times speedup. However, the gain shrinks at large batch sizes, where the target pass is no longer nearly free. It also shrinks with a poorly matched draft, since $\alpha = 0.5$ gives only 1.94 tokens per round.

## Latency diagnosis

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#latency-diagnosis" data-from="A long wait before the reply begins and a slow stream" data-to="scheduling or launch overhead">How would you diagnose a slow first token versus a slow token stream?</p>
</aside>

A long wait before the reply begins and a slow stream of tokens usually have different causes. TTFT diagnoses the initial wait, and TPOT measures the pace once the reply starts. Measuring both on an idle server and under load separates the cost of one request from the cost of sharing the server.

| Symptom | Likely cause | What to measure | Usual fix |
|---|---|---|---|
| High TTFT on long prompts | Prefill compute grows with prompt length | TTFT against prompt length on an idle server | Prefix caching of shared system prompts, shorter prompts, or tensor parallelism, which splits each weight matrix across several GPUs so they share the arithmetic |
| High TTFT only under load | Queueing, or new prefills waiting behind others | Queue time versus prefill time per request | More replicas, chunked prefill |
| Slow tokens at batch 1 | Weight reads per step | TPOT against the bandwidth floor | int8 or int4 weights, speculative decoding |
| Slow tokens only at high load | Cache reads grow with batch and context | TPOT against batch size and average context | Cap batch size, quantize the cache, choose a grouped query attention model |
| Requests rejected or preempted | Cache memory full | Cache blocks in use and preemption count | PagedAttention, lower max tokens, more GPUs |
| Looping or rambling output | Decoding settings | Repeat rate and stop reasons per request | Mild presence penalty, stop sequences, min p |

Comparing measured TPOT with the floor for the bytes being read separates the causes in the middle rows. A TPOT near the floor leaves only fewer bytes per token or more tokens per read, while a TPOT far above it means something other than reading is taking the time, such as scheduling or launch overhead.

Consider an illustrative chat deployment of the 7B on one H100. Its load figures are made up for the example, while the byte counts follow from the model's shape. At busy hours TTFT stays small, but TPOT is about 15 ms, nearly four times the 4.0 ms batch-1 floor. The server is running the long-context batch from the batching section, so the byte count predicts 14.3 ms and the GPU is already reading as fast as it can. That is the fourth row, and 72% of each step's bytes are cache. Int4 weights would cut about 10 GB from each step's read, while an 8-bit cache would cut about 17 GB, so the cache is the larger target even though quantizing weights is the familiar move. [Inference Systems at Scale](/tutorials/llm-deep-dive/inference-systems-at-scale/#serving-diagnosis) continues [the table](#table-symptom-likely-cause) for servers that already use continuous batching and paged memory.

## Key takeaways

- Greedy decoding takes the argmax at each step; beam search keeps the $W$ best partial outputs, which helps short tasks with one right answer and makes open-ended text bland.
- Temperature divides the logits by $\tau$ before softmax: $\tau < 1$ sharpens, $\tau > 1$ flattens, the ranking never changes, and $\tau \to 0$ is greedy decoding.
- Top k keeps a fixed number of tokens, top p keeps a fixed probability mass, and min p keeps tokens above a fraction of the leader; penalties, then temperature, then truncation is the usual order.
- Prefill processes the prompt in parallel and is compute bound, which sets TTFT; decode produces one token per step and is memory bandwidth bound, which sets TPOT; a reply takes about TTFT $+ (m-1) \times$ TPOT.
- KV cache bytes per token $= 2 \cdot L \cdot h_{\text{kv}} \cdot d_{\text{head}} \cdot s$, which is 0.5 MiB for the 7B, so the cache, not the weights, limits how many users fit.
- At batch 1 the decode floor is weight bytes divided by bandwidth, 4.0 ms for the 7B on an H100; batching reuses each weight read for $b$ tokens until per-sequence cache reads dominate.
- Continuous batching refills finished slots every step; PagedAttention stores the cache in fixed blocks so memory is not wasted on reservations or fragmentation.
- Weight-only quantization speeds memory-bound decode, W8A8 or FP8 also speeds compute-bound prefill, and speculative decoding yields $(1-\alpha^{\gamma+1})/(1-\alpha)$ tokens per target pass without changing the output distribution.

Every prompt token adds prefill work and every token kept in context occupies cache memory, so these costs price every way of adapting a model to a task.

---

**Related**: [Language Modeling](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/) · [Attention](/tutorials/llm-fundamentals/attention-and-positional-information/) · [Transformer Block](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/) · [Serving Systems](/tutorials/llm-deep-dive/inference-systems-at-scale/) · [Efficient Attention](/tutorials/llm-deep-dive/efficient-attention-mechanisms/)
