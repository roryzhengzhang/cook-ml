---
title: "Pretraining"
description: "How a data corpus, deduplication, sequence packing, AdamW, mixed precision and a 6ND compute budget turn a random network into a base model."
sidebar:
  order: 5
  label: "Pretraining"
lastUpdated: 2026-12-03
---

**Pretraining** is the first and by far the largest stage of training. The model predicts the next token across a large corpus and updates its weights after each batch, and this is where most of what it knows and most of its compute come from. The [example story model](/tutorials/llm-fundamentals/#story-model) went from guessing to writing short stories this way in about 21 minutes on one Apple M4 Max. On stories held out from training, its loss fell from 8.08 nats per token, close to a uniform guess over its 4,096 token IDs, to 1.049. The corpus decides what the model sees, the optimizer turns each batch's errors into weight updates, and the compute budget limits how large the model and how long the run can be. The result is a **base model**: the pretrained model, before any instruction tuning.

![Pretraining pipeline](/images/llm-fundamentals/15e-pretraining-pipeline.png)

[The figure](#fig-pretraining-pipeline) traces that loop.

## The pretraining corpus

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#the-pretraining-corpus" data-from="Raw web pages need cleaning first" data-to="uses a classifier to select English pages">What steps turn raw web crawl pages into usable training text?</p>
</aside>

A pretraining corpus can be narrow when the model needs to learn one kind of writing. For instance, the [example story model](/tutorials/llm-fundamentals/#story-model) trains on [TinyStories](https://arxiv.org/abs/2305.07759). The dataset contains about 2.1 million short stories that GPT-3.5 and GPT-4 wrote using vocabulary familiar to a 3- to 4-year-old. Eldan and Li designed it so that even a small model could learn to write fluent stories.

General-purpose models draw from many sources. Much of their text comes from web crawls. A crawler follows links and downloads pages, and Common Crawl makes those pages available in an open archive. Teams also select sources that teach particular skills, including public code, books, scientific papers and Wikipedia. [Llama 2](https://arxiv.org/abs/2307.09288) trained its 7B model on 2 trillion tokens of public text.

Raw web pages need cleaning first. A **text extractor** pulls the main content from a page. Stripping menus, ads and footers keeps the same navigation text from showing up in thousands of articles. **Language identification** estimates which language a passage is written in, so a multilingual pipeline can apply different filters by language and count how many clean tokens each language contributes. For example, [FineWeb](https://arxiv.org/abs/2406.17557) extracts main text from HTML and uses a classifier to select English pages.

Past a certain size, what the corpus contains matters more than how much of it there is. A crawl is full of copies, boilerplate and spam, and training on them spends tokens without teaching the model much. The next two sections cover how a pipeline decides what to keep and in what proportions.

## Deduplication and quality filtering

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#deduplication-and-quality-filtering" data-from="Repeated documents cause three problems" data-to="or better accuracy in fewer steps">Why deduplicate a pretraining corpus?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#deduplication-and-quality-filtering" data-from="Comparing shingle sets for every pair is too slow" data-to="most pairs are never checked">How does MinHash find near duplicates without comparing every pair?</p>
</aside>

Repeated documents cause three problems. They spend training tokens on text the model has already seen, they make verbatim **memorization** more likely, and copies of benchmark questions inflate test scores. **Deduplication** removes copies before training. [Lee et al.](https://arxiv.org/abs/2107.06499) found about ten times less memorized text in model outputs after deduplication, with comparable or better accuracy in fewer steps.

Exact copies are cheap to find. A hash function maps a document to a fixed-size number. Copies get the same number, so the pipeline can keep one document per hash. The [example story model](/tutorials/llm-fundamentals/#story-model)'s pipeline normalizes Unicode, whitespace and capitalization before hashing with SHA-256, so stories that differ only in spacing or case also match.

A **near duplicate** differs in small details, such as a timestamp. One changed character changes the whole hash, so near duplicates need a way to compare pieces of the text. A **shingle** is a short run of consecutive words. Taking a shingle at every starting position turns each document into a set of overlapping phrases.

**Jaccard similarity** $J$ divides the number of shared shingles by the number of distinct shingles across both documents. It ranges from 0 for disjoint sets to 1 for identical sets. A pipeline might treat pairs above 0.8 as duplicates.

Comparing shingle sets for every pair is too slow, since a billion documents give about $5\times10^{17}$ pairs. **MinHash** gives each document a short signature instead. Each of $k$ hash functions assigns a number to every shingle, and the document keeps only the smallest number for each function. Two documents agree on that minimum when the smallest value across their combined shingles comes from a shingle they share, which happens with probability $J$. The fraction of matching signature entries therefore estimates $J$. A further step called locality-sensitive hashing compares only documents whose signatures already agree on a block of entries, so most pairs are never checked.

### Practice: A near duplicate check by hand

Two eight-word story openings differ only in the game the children play. Their three-word shingles give an exact similarity to compare with the MinHash estimate.

<details class="cm-steps not-content" data-walkthrough="a-near-duplicate-check-by-hand">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> MinHash deduplication</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">Two sentences that differ in a single word are cut into overlapping three-word shingles. Four hash functions turn each sentence into a short signature, and the matching minimums estimate how much the two overlap without comparing them word by word.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>Each opening produces six three-word shingles. “Lily and Ben played tag in the park” shares “lily and ben,” “and ben played” and “in the park” with the version where they play ball. Counting the three shared shingles once gives <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6</mn><mo>+</mo><mn>6</mn><mo>−</mo><mn>3</mn><mo>=</mo><mn>9</mn></mrow><annotation encoding="application/x-tex">6+6-3=9</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">6</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">+</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">6</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">3</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">9</span></span></span></span> distinct shingles. The Jaccard similarity is <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3</mn><mi mathvariant="normal">/</mi><mn>9</mn><mo>≈</mo><mn>0.333</mn></mrow><annotation encoding="application/x-tex">3/9 \approx 0.333</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">3/9</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.333</span></span></span></span>.</span></div><img src="/images/steps/15e-minhash-shingles/step-01.png" alt="Step 1 of 4, MinHash deduplication" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>The first hash gives “ben played tag” a value of 7 and “in the park” a value of 10. For the tag opening, 7 is the smallest of its six values. The ball opening lacks “ben played tag,” so its smallest value is 10. The first signature entries differ.</div><img src="/images/steps/15e-minhash-shingles/step-02.png" alt="Step 2 of 4, MinHash deduplication" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>The four minimums are <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>7</mn><mo separator="true">,</mo><mn>22</mn><mo separator="true">,</mo><mn>7</mn><mo separator="true">,</mo><mn>8</mn><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">(7,22,7,8)</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mopen">(</span><span class="mord">7</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">22</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">7</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">8</span><span class="mclose">)</span></span></span></span> for the tag opening and <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mn>10</mn><mo separator="true">,</mo><mn>22</mn><mo separator="true">,</mo><mn>19</mn><mo separator="true">,</mo><mn>8</mn><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">(10,22,19,8)</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mopen">(</span><span class="mord">10</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">22</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">19</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">8</span><span class="mclose">)</span></span></span></span> for the ball opening. Only the second and fourth entries match. MinHash estimates the similarity at <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mi mathvariant="normal">/</mi><mn>4</mn><mo>=</mo><mn>0.50</mn></mrow><annotation encoding="application/x-tex">2/4=0.50</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">2/4</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.50</span></span></span></span>.</span></div><img src="/images/steps/15e-minhash-shingles/step-05.png" alt="Step 3 of 4, MinHash deduplication" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>Four hashes give a noisy estimate. Its standard deviation is <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msqrt><mrow><mi>J</mi><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>J</mi><mo stretchy="false">)</mo><mi mathvariant="normal">/</mi><mi>k</mi></mrow></msqrt></mrow><annotation encoding="application/x-tex">\sqrt{J(1-J)/k}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.24em;vertical-align:-0.305em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.935em;"><span class="svg-align" style="top:-3.2em;"><span class="pstrut" style="height:3.2em;"></span><span class="mord" style="padding-left:1em;"><span class="mord mathnormal" style="margin-right:0.0962em;">J</span><span class="mopen">(</span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mord mathnormal" style="margin-right:0.0962em;">J</span><span class="mclose">)</span><span class="mord">/</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span></span></span><span style="top:-2.895em;"><span class="pstrut" style="height:3.2em;"></span><span class="hide-tail" style="min-width:1.02em;height:1.28em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.28em" viewBox="0 0 400000 1296" preserveAspectRatio="xMinYMin slice"><path d="M263,681c0.7,0,18,39.7,52,119
c34,79.3,68.167,158.7,102.5,238c34.3,79.3,51.8,119.3,52.5,120
c340,-704.7,510.7,-1060.3,512,-1067
l0 -0
c4.7,-7.3,11,-11,19,-11
H40000v40H1012.3
s-271.3,567,-271.3,567c-38.7,80.7,-84,175,-136,283c-52,108,-89.167,185.3,-111.5,232
c-22.3,46.7,-33.8,70.3,-34.5,71c-4.7,4.7,-12.3,7,-23,7s-12,-1,-12,-1
s-109,-253,-109,-253c-72.7,-168,-109.3,-252,-110,-252c-10.7,8,-22,16.7,-34,26
c-22,17.3,-33.3,26,-34,26s-26,-26,-26,-26s76,-59,76,-59s76,-60,76,-60z
M1001 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.305em;"><span></span></span></span></span></span></span></span></span>,</span> about 0.24 with <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi><mo>=</mo><mn>4</mn></mrow><annotation encoding="application/x-tex">k=4</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">4</span></span></span></span> hashes and 0.042 with 128. Both the estimate and the exact score here are below a similarity cutoff of 0.8.</div><img src="/images/steps/15e-minhash-shingles/step-06.png" alt="Step 4 of 4, MinHash deduplication" loading="lazy" decoding="async"></li>
</ol>
</details>

One changed word removes half the shingles of a short opening but barely touches a long document. For example, in a document with about a thousand shingles, the same change (one word sits in three shingles) leaves $J\approx0.994$, well above the cutoff.

Deduplication leaves behind material such as cookie notices, keyword spam and garbled translations. A heuristic filter applies hand-written rules. [Gopher](https://arxiv.org/abs/2112.11446), for example, dropped documents with unusual lengths, unusual average word lengths or too few words containing a letter. A **quality classifier** learns to score documents from labeled examples instead. FineWeb trained one on a larger model's judgments of educational value and kept a 1.3 trillion token subset. Models trained on that subset scored higher on knowledge and reasoning benchmarks than models trained on unfiltered FineWeb.

Both kinds of filter have a threshold to tune. For example, a lower similarity cutoff catches more duplicates but also matches pages that only share a template. Similarly, a strict quality classifier can discard dialect or informal writing that its reference texts lacked. A team can sample rejected pages near the cutoff and compare validation results at the same token budget to check whether the stricter filter helped.

Pipelines also filter for privacy, safety and evaluation integrity.

- **Personally identifiable information** (PII) includes details such as email addresses and phone numbers. A pipeline can detect common patterns and replace them with placeholders.
- A toxicity filter scores text against a policy threshold and removes material that crosses it.
- **Decontamination** removes benchmark material from the training corpus. Matching runs of 8 to 13 words can flag likely copies. The example story model rejects any training story whose hash matches one of its 1,500 validation stories. The [contamination section](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#benchmark-contamination) covers how to measure score inflation.

## Data mixtures

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#data-mixtures" data-from="An epoch is one pass through a source" data-to="small beyond about sixteen">Why upsample small high-quality sources, and how many repeats are safe?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#data-mixtures" data-from="Whether a mixture works is an empirical question" data-to="its held-out loss starts rising">How would you compare data mixtures without a full-size training run?</p>
</aside>

Once the sources are clean, the team decides how much of the token budget each one gets. A **data mixture** specifies which sources supply training tokens, and each source's share of the budget is its **mixture weight**. The [example story model](/tutorials/llm-fundamentals/#story-model) puts its whole budget into TinyStories. By contrast, [LLaMA 1](https://arxiv.org/abs/2302.13971) drew about two thirds of its tokens from Common Crawl and the rest from a second filtered crawl, code, Wikipedia, books, arXiv and StackExchange.

An **epoch** is one pass through a source. When the run draws more tokens from a source than it holds, the source repeats. Giving a source a larger weight than its share of the available tokens is **upsampling**. Small, high-quality sources such as books and Wikipedia are often upsampled. For example, LLaMA 1 read Wikipedia about 2.45 times.

Repeats are cheap up to a point. In [Muennighoff et al.](https://arxiv.org/abs/2305.16264), up to about four passes were nearly as useful as fresh tokens. Returns fell with further passes and were small beyond about sixteen. The example story model reads about 91 percent of its training pool once, so it never repeats a story.

[The table](#table-source-clean-tokens-available) shows one possible mix for a 2 trillion token run with 3.28 trillion clean tokens available.

| Source | Clean tokens available | Mixture weight | Tokens drawn | Epochs |
|---|---|---|---|---|
| Web | 3,000B | 72% | 1,440B | 0.48 |
| Code | 200B | 16% | 320B | 1.6 |
| Books | 40B | 6% | 120B | 3.0 |
| Papers | 30B | 4% | 80B | 2.7 |
| Wikipedia | 10B | 2% | 40B | 4.0 |
| Total | 3,280B | 100% | 2,000B | |

Sampling in proportion to size would give the web 91.5 percent of the budget and Wikipedia 0.3 percent. [The table](#table-source-clean-tokens-available) reads the web less than half a pass instead. The freed budget pays for 1.6 to 4 passes through each of the smaller sources, which stays in the range where repeats are nearly free.

One common way to propose such weights is square-root sampling. Each source's weight is proportional to the square root of its size, which shrinks the web-to-Wikipedia ratio from 300 to 1 to about 17 to 1. The proposed weights are only a starting point, and the number of repeats and held-out results decide whether to use them.

<details class="cm-collapse" id="smoothing-mixture-weights">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">The general formula for smoothing mixture weights</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Square-root sampling is one case of a family that raises each source size to a power before turning the sizes into shares.

$$
w_i = \frac{n_i^{1/T}}{\sum_j n_j^{1/T}}
$$

Here $n_i$ is the available token count for source $i$, $w_i$ is its share and the denominator adds the adjusted sizes across all sources $j$. At $T=1$, sampling follows the original sizes. At $T=2$, the weights are proportional to the square roots. Larger $T$ brings the shares closer together. Papers often call $T$ a temperature, but it is a different setting from the sampling temperature used when generating text.

With $T=2$, Wikipedia's adjusted size is $\sqrt{10} \approx 3.16$ in [the table](#table-source-clean-tokens-available)'s units. The adjusted sizes add up to 83.88, so Wikipedia gets $3.16/83.88 \approx 3.77$ percent of the training budget. At 2 trillion training tokens, that means drawing 75.4 billion tokens from a source with 10 billion unique tokens, about 7.5 epochs. That is past the four passes that are nearly free, so a team might cap Wikipedia's weight below the rule's proposal.

</details>

Whether a mixture works is an empirical question, and full-size runs are too expensive to try many. A **proxy model** is a small model trained to test a choice for a larger one. A team trains proxies on candidate mixtures at the same model size and token budget and compares them on the same held-out text and task evaluations. Measuring held-out loss for each source shows problems the average hides. For example, a source may be repeating too often if its training loss keeps falling while its held-out loss starts rising.

<details class="cm-collapse" id="data-mixture-scaling-laws">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Learning mixture weights: DoReMi and mixture scaling laws</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

[DoReMi](https://arxiv.org/abs/2305.10429) first trains a reference model on an initial mixture. During a second run, it gives more weight to sources where the proxy's loss is high relative to the reference. A large gap suggests there is room to learn. The method averages the weights it learned and uses them to sample data for the larger model.

Suppose 16 percent code works well on a small model. However, the 7B run might benefit from 24 percent code. A **data mixture scaling law** predicts held-out loss from model size, token budget and the mixture weights. By contrast, the compute-optimal law in the [compute optimal scaling](#compute-optimal-scaling) section works with a given data distribution.

In a proposed experiment, a team tries 8, 16 and 24 percent code across several small model sizes and token budgets. As the code share changes, the other shares are rescaled proportionally. All runs use the same tokenizer and validation sets.

The team fits a curve for code loss and another for general-text loss, then projects both to the target budget. A mixture can improve code loss and still exceed the limit on general-text loss. A larger run checks the prediction before the team commits the full budget. [Scaling Laws for Optimal Data Mixtures](https://arxiv.org/abs/2507.09404) tests this approach on larger runs and unseen mixtures.

</details>

## Sequence packing

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#sequence-packing" data-from="Packing creates a new problem" data-to="document masking in more detail">What is sequence packing, and why does it need a document mask?</p>
</aside>

Training batches use windows of the same length so the hardware can process a rectangular block of tokens. The [example story model](/tutorials/llm-fundamentals/#story-model) uses windows of $n=512$ tokens and calls each window a row. Documents rarely fill a row exactly. Padding fills the leftover slots with a dummy token that the loss ignores, which wastes compute.

**Sequence packing** uses that space for other documents. A simple version joins documents into one stream, separated by an end-of-document token, and cuts the stream every $n$ tokens. In the example below, four short documents need four padded windows of 8 tokens, half of them padding, but fit into two full windows when packed.

<details class="cm-steps not-content" data-anim="15e-sequence-packing">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Sequence packing</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">Four short documents, each closed by an end-of-document token, have to fill training windows of 8 tokens. The example compares padding each document with packing them back to back, then adds the mask that stops packed documents from reading each other.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>Four documents of different lengths. Each one ends with an end-of-document token, so they hold 5, 3, 4 and 4 tokens, 16 in total, and the training window holds n = 8 tokens.</p><img src="/images/steps/15e-sequence-packing/step-01.png" alt="Step 1 of 5: Four documents of different lengths. Each one ends with an end-of-document token, so they hold 5, 3, 4 and 4 tokens, 16 in total, and the training window holds n = 8 tokens." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>Padding gives each document its own window and fills the rest with a pad token that the loss ignores. Four windows hold 32 slots, 16 of them padding, so half of the compute spent on this batch is wasted.</p><img src="/images/steps/15e-sequence-packing/step-02.png" alt="Step 2 of 5: Padding gives each document its own window and fills the rest with a pad token that the loss ignores. Four windows hold 32 slots, 16 of them padding, so half of the compute spent on this batch is wasted." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>Packing concatenates the documents into one stream and cuts it every 8 tokens. The same 16 tokens fit in two full windows, and the end-of-document token marks where one document stops and the next begins.</p><img src="/images/steps/15e-sequence-packing/step-03.png" alt="Step 3 of 5: Packing concatenates the documents into one stream and cuts it every 8 tokens. The same 16 tokens fit in two full windows, and the end-of-document token marks where one document stops and the next begins." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>Window 1 holds documents A and B. A causal mask alone lets each token read every earlier token, 8 × 9 / 2 = 36 pairs, and 15 of them let B1, B2 and its end token read document A, an unrelated text.</p><img src="/images/steps/15e-sequence-packing/step-04.png" alt="Step 4 of 5: Window 1 holds documents A and B. A causal mask alone lets each token read every earlier token, 8 × 9 / 2 = 36 pairs, and 15 of them let B1, B2 and its end token read document A, an unrelated text." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>A document mask removes those 15 pairs, leaving 15 inside A plus 6 inside B. Without it the model learns from false context. The example story model uses the same mask on its rows of 512 tokens, where packed stories never read each other.</p><img src="/images/steps/15e-sequence-packing/step-05.png" alt="Step 5 of 5: A document mask removes those 15 pairs, leaving 15 inside A plus 6 inside B. Without it the model learns from false context. The example story model uses the same mask on its rows of 512 tokens, where packed stories never read each other." loading="lazy" decoding="async"></li>
</ol>
</details>

Packing creates a new problem. The [causal mask](/tutorials/llm-fundamentals/attention-and-positional-information/) lets each token read every earlier token in its window, so a token in the second document can read the first, an unrelated text. A **document mask** blocks those cross-document pairs. One implementation gives each token a document ID and lets it attend only to positions with the same ID. [Llama 3](https://arxiv.org/abs/2407.21783) found little difference from the mask in ordinary pretraining and a benefit when training on long sequences. The Deep Dive covers [document masking](/tutorials/llm-deep-dive/domain-adaptation-and-fine-tuning/#document-masking) in more detail.

The example story model uses a variant that never cuts a story in two. When the next story does not fit in the space left, it pads the rest of the row and starts a new one. Keeping every story whole has a cost. Only about 69 percent of its row slots hold real training targets.

## AdamW

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#adamw" data-from="In the original Adam implementation, the decay went into the gradient" data-to="leaves the RMSNorm gains alone">How does AdamW's weight decay differ from Adam with L2 regularization?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#adamw" data-from="Both averages start at zero, which pulls the first estimates down" data-to="raised to the step number">Why does Adam need bias correction?</p>
</aside>

With batches ready, the optimizer turns each batch's loss into weight updates. Plain gradient descent steps against the gradient $g$ of each parameter $\theta$, as in $\theta\leftarrow\theta-\eta g$, where the learning rate $\eta$ scales the step. Language-model pretraining almost always uses a refinement called AdamW.

Two problems with plain gradient descent motivate it. Batch gradients are noisy, and **momentum** smooths them with a running average, so a direction that persists across batches has more influence. Gradients also vary greatly in size across parameters. [Adam](https://arxiv.org/abs/1412.6980) keeps a running average of squared gradients for each parameter and divides the update by its square root. Parameters with consistently large gradients get a larger divisor, so every parameter takes steps of a similar size.

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2
$$

Here $t$ counts updates and $g_t$ is the gradient at update $t$. The first moment $m_t$ averages gradients. The second moment $v_t$ averages squared gradients. Their decay rates $\beta_1=0.9$ and $\beta_2=0.95$ give them effective windows of roughly 10 and 20 steps.

Both averages start at zero, which pulls the first estimates down. **Bias correction** divides each average by one minus its decay rate raised to the step number.

$$
\hat m_t = \frac{m_t}{1-\beta_1^{\,t}}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^{\,t}}, \qquad \theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\right)
$$

The corrected moments are $\hat m_t$ and $\hat v_t$. The small constant $\epsilon=10^{-8}$ keeps the denominator nonzero. The term with $\lambda$ controls **weight decay**, which pulls weights slightly toward zero on each step.

In the original Adam implementation, the decay went into the gradient, so it was divided by $\sqrt{\hat v_t}$ along with everything else, and weights with large gradients barely decayed. **AdamW** decouples the two, as in the formula above. Decay is applied directly to the weights, outside the adaptive scaling, so each weight selected for decay shrinks by the same fraction $\eta\lambda$ per step ([Loshchilov and Hutter](https://arxiv.org/abs/1711.05101)). The [example story model](/tutorials/llm-fundamentals/#story-model) uses $\lambda=0.1$. It decays the weight matrices and the shared embedding table and leaves the RMSNorm gains alone.

One consequence matters for the next section. On the first update, bias correction gives $\hat m_1=g_1$ and $\hat v_1=g_1^2$, so the ratio $\hat m_1/\sqrt{\hat v_1}$ is $+1$ or $-1$. The first step has size $\eta$ against the sign of $g_1$, however large or small the gradient was.

### Practice: One AdamW step on one parameter

A single parameter starts at $\theta_0 = 0.5$ and receives a gradient $g_1 = 2.0$. The run uses a teaching learning rate $\eta = 0.01$, $\beta_1 = 0.9$, $\beta_2 = 0.95$ and $\lambda = 0.1$.

1. The raw moments are $m_1 = 0.1\times2.0 = 0.2$ and $v_1 = 0.05\times2.0^2 = 0.2$. Bias correction divides them by $0.1$ and $0.05$, giving $\hat m_1 = 2.0$ and $\hat v_1 = 4.0$.
2. The ratio is $2.0/\sqrt{4.0} = 1$, so the gradient part of the step is $\eta = 0.01$.
3. Decay subtracts $\eta\lambda\theta_0 = 0.01\times0.1\times0.5 = 0.0005$, so $\theta_1 = 0.5 - 0.01 - 0.0005 = 0.4895$.

With a gradient of 200 instead of 2, the ratio is still 1 and $\theta_1$ is unchanged. By contrast, plain gradient descent with the same $\eta$ would jump to $0.5 - 0.01\times200 = -1.5$.

## Learning rate schedules

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#learning-rate-schedules" data-from="The first AdamW step shows why warmup helps" data-to="average over many batches">Why do Adam-trained LLMs need learning rate warmup?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#learning-rate-schedules" data-from="Warmup stable decay is a common alternative" data-to="without restarting the run">What does warmup stable decay offer over cosine decay?</p>
</aside>

The learning rate does not stay fixed. A **learning rate schedule** sets $\eta$ at each step. Small early steps give the optimizer's averages time to become reliable, and smaller steps near the end let the weights settle. **Warmup** handles the start by raising $\eta$ linearly from near zero to its peak over the first $W$ steps.

**Cosine decay** then lowers $\eta$ along half a cosine wave to a floor $\eta_{\min}$ by the last step $T$, following [Loshchilov and Hutter](https://arxiv.org/abs/1608.03983). The [example story model](/tutorials/llm-fundamentals/#story-model) uses this shape.

$$
\eta(t) = \eta_{\max}\frac{t}{W} \;\text{ for } t<W, \qquad \eta(t) = \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\left(1+\cos\frac{\pi(t-W)}{T-W}\right) \;\text{ for } t\ge W
$$

The current step is $t$. The example story model warms up for $W=640$ of its $T=8{,}000$ steps. The rate rises to $\eta_{\max}=6\times10^{-4}$ and decays to a floor of $\eta_{\min}=6\times10^{-5}$. Halfway through the decay, the cosine term is zero and the rate is $3.3\times10^{-4}$.

The first AdamW step shows why warmup helps. That step has size $\eta$ whatever the gradient, so one noisy batch can move every weight by the full learning rate. The story model's weights start with a standard deviation of 0.02, so a first step of $6\times10^{-4}$ would be 3 percent of their typical size, in a direction set by a single batch. With warmup, the first step is $6\times10^{-4}/640\approx9.4\times10^{-7}$. By the time the rate peaks, $m$ and $v$ average over many batches.

**Warmup stable decay** is a common alternative. It keeps the peak rate for most of the run and decays only at the end. In [the figure](#fig-learning-rate-schedules), decay starts at step 7,200, or 90 percent of the way through, a schedule popularized by [MiniCPM](https://arxiv.org/abs/2404.06395). Because the stable phase is shared, a team can branch off it at several token counts and give each branch a short decay. That gives finished checkpoints at each token count without restarting the run.

![Learning rate schedules](/images/llm-fundamentals/15e-learning-rate-schedules.png)

## Batch size and learning rate

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#batch-size-and-learning-rate" data-from="A larger batch averages out more gradient noise" data-to="against validation loss at the same token budget">How should the learning rate change when you double the batch size?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#batch-size-and-learning-rate" data-from="The rule stops working past the critical batch size" data-to="as training proceeds and the loss falls">What is the critical batch size?</p>
</aside>

The right peak rate also depends on how many examples sit behind each update. The **effective batch size** counts the training targets behind one optimizer step. When a batch does not fit in memory, **gradient accumulation** splits it into smaller microbatches, runs them one after another and adds their gradients before a single update.

The [example story model](/tutorials/llm-fundamentals/#story-model) takes 16 rows per update as four microbatches of 4 rows, so it keeps activations for only 4 rows at a time. Each update averages about 5,700 real targets. The loss for the update is the sum of token losses divided by the total number of real targets across all four microbatches, so a row with more padding contributes fewer terms. In a distributed run, the effective batch also includes the rows processed in parallel on the other GPUs.

A larger batch averages out more gradient noise but gives fewer updates for the same tokens, so each update should be larger. For example, two small steps at rate $\eta$ on batch gradients of 0.2 and 0.4 move about $0.6\eta$ in total. Merging the batches gives one update with an average gradient of 0.3, and it takes a rate of $2\eta$ to move as far. That is the intuition behind the **linear scaling rule** for stochastic gradient descent, which scales the learning rate in proportion to the batch size ([Goyal et al.](https://arxiv.org/abs/1706.02677)). With AdamW, the running moments, warmup and gradient clipping (see [Loss spikes](#loss-spikes)) also affect the step, so a proportional increase is a starting hypothesis to test against validation loss at the same token budget.

The rule stops working past the **critical batch size**, which [McCandlish et al.](https://arxiv.org/abs/1812.06162) describe as the rough point where doubling the batch no longer comes close to halving the updates needed to reach the same loss. Beyond it, added examples mostly repeat what the gradient already says. A larger batch can still improve hardware throughput, but it costs more tokens for the same progress. The point tends to grow as training proceeds and the loss falls.

## Dropout

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#dropout" data-from="Many large pretraining runs use dropout of 0" data-to="uses zero in both phases">Why do many large pretraining runs use zero dropout?</p>
</aside>

The size of the corpus also changes which regularizers are worth using. **Dropout** randomly zeros some activations during training. With a dropout probability of 0.1, about one in ten activations is zeroed on each pass and the rest are multiplied by $1/0.9$ to preserve their expected value. Evaluation uses all activations at their usual scale.

Many large pretraining runs use dropout of 0. A vast corpus seen once or a few times already exposes the model to varied examples, so the extra noise often provides little benefit. By contrast, a much smaller fine-tuning set may repeat across several passes, giving the model more opportunity to memorize it. [PaLM](https://arxiv.org/html/2204.02311#S5) used zero dropout in pretraining and 0.1 in most fine-tuning runs. The example story model uses zero in both phases.

## Mixed precision

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#mixed-precision" data-from="fp16 has a narrow exponent range" data-to="prefer bf16 on hardware that supports it">Why do large runs prefer bf16 over fp16?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#mixed-precision" data-from="bf16 pays for its range with precision" data-to="keeps the weights, Adam moments, loss and softmax in fp32">Why keep fp32 master weights in mixed precision training?</p>
</aside>

So far, every number in training has been a 32-bit float (**fp32**), 4 bytes each. The [example story model](/tutorials/llm-fundamentals/#story-model) trains this way on Apple Silicon. On NVIDIA GPUs it uses bf16 for its matrix multiplications, as described below. Smaller number formats cut the memory needed for activations and speed up matrix multiplications on modern GPUs. **Mixed precision** training does the heavy arithmetic in a 16-bit format and keeps fp32 wherever small differences matter.

Floating point works like scientific notation in base two. The sign bit stores the sign. The exponent bits set the range of magnitudes, and the mantissa bits set how finely the numbers are spaced. The two 16-bit formats split their bits differently. [Kalamkar et al.](https://arxiv.org/abs/1905.12322) studied deep learning training in bf16.

| Format | Sign bits | Exponent bits | Mantissa bits | Largest value |
|---|---|---|---|---|
| fp32 | 1 | 8 | 23 | about $3.4\times10^{38}$ |
| fp16 | 1 | 5 | 10 | 65,504 |
| bf16 | 1 | 8 | 7 | about $3.4\times10^{38}$ |

**fp16** has a narrow exponent range. For example, an activation of $10^5$ overflows to infinity. At the other end, its smallest positive value is about $6\times10^{-8}$, so a gradient of $10^{-8}$ underflows to zero. The mixed precision recipe of [Micikevicius et al.](https://arxiv.org/abs/1710.03740) adds **loss scaling**, which multiplies the loss before backpropagation so small gradients stay in range. A factor of 1,024 raises the example gradient to about $10^{-5}$. The optimizer divides by the same factor before updating the weights and skips an update if the gradients overflowed.

**bf16** keeps fp32's exponent range with fewer significant digits, so it represents both $10^5$ and $10^{-8}$. That is why bf16 training usually needs no loss scaling, and why large runs prefer bf16 on hardware that supports it. The Deep Dive covers when [loss scaling](/tutorials/llm-deep-dive/numerics-and-training-stability/#loss-scaling) is still needed.

![Float formats](/images/llm-fundamentals/15e-float-formats.png)

bf16 pays for its range with precision, so small updates can round away. For example, around 0.02, adjacent bf16 values are spaced $2^{-13}\approx0.000122$ apart. A change smaller than half the gap, about 0.000061, rounds back to the old value. The example story model's final learning rate is $6\times10^{-5}$, just below that half gap, so an Adam update of about that size would disappear if the weight were stored only in bf16. By contrast, around 0.02 the fp32 gap is about $2\times10^{-9}$, so the same step registers.

This is why mixed precision keeps **master weights**, an fp32 copy of every weight that receives the optimizer's updates. The 16-bit copies used in the forward and backward passes are made from it. Long sums such as [softmax](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax) normalizers and the loss also stay in fp32. On CUDA, bf16 autocast in PyTorch does this automatically. It converts matrix product inputs to bf16 on the fly and keeps the weights, Adam moments, loss and softmax in fp32.

## Optimizer memory

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#optimizer-memory" data-from="Each parameter needs its weight, its gradient and Adam" data-to="more than one 80 GB H100 can hold">How many bytes per parameter does training with Adam need, and why?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#activation-checkpointing" data-from="Activation checkpointing, also called gradient checkpointing, trades compute" data-to="free the most bytes for the least work">What does activation checkpointing trade, and roughly what does it cost?</p>
</aside>

Mixed precision sets how many bytes each number takes. The next question is how many numbers training keeps for each parameter. Each parameter needs its weight, its gradient and Adam's two averages $m$ and $v$. Those averages make up the **optimizer state**. The [example story model](/tutorials/llm-fundamentals/#story-model) stores all four in fp32, or $4+4+4+4=16$ bytes per parameter. That comes to about 176 MB for its 11 million parameters, four times the 44 MB of weights alone.

Mixed precision does not shrink the total. In one common layout, bf16 weights and gradients cost 2 bytes each. The fp32 master weights and the two Adam averages cost 4 bytes each. That is $2+2+4+4+4=16$ bytes per parameter again. A 7B-class model with 6.74 billion parameters needs about 108 GB, more than one 80 GB H100 can hold.

![Training memory](/images/llm-fundamentals/15e-training-memory.png)

Large runs therefore split the work across many GPUs: data parallelism gives each GPU different rows of the batch, tensor parallelism splits each weight matrix across GPUs, pipeline parallelism gives each GPU a slice of the layers, and ZeRO shards the weights, gradients and optimizer state across the data-parallel GPUs, so 8 GPUs hold about 13.5 GB each of the 7B model's 108 GB. The [Parallelism](/tutorials/llm-deep-dive/distributed-training-and-parallelism/) Deep Dive covers each scheme.

The 16 bytes per parameter leave out **activations**, the intermediate values saved from the forward pass for backpropagation. They grow with the number of rows in flight and with their length. For example, the story model's output logits alone take $512\times4{,}096\times4$ bytes, about 8.4 MB, per row in fp32. At 7B scale, the formula from [Korthikanti et al.](https://arxiv.org/abs/2205.05198) gives about 18 GB of 16-bit activations for one 4,096-token window. That figure assumes the attention score matrices are not stored. FlashAttention or selective recomputation rebuilds them during the backward pass instead. Storing them for all 32 heads in all 32 blocks would add about 86 GB, for roughly 104 GB in all.

### Activation checkpointing

**Activation checkpointing**, also called gradient checkpointing, trades compute for that memory. It keeps a few boundary tensors, such as the input to each decoder block. It reruns the block during the backward pass to recreate the values it needs, then frees them once the gradients are computed. The rerun uses the same weights and, if dropout is enabled, the same random masks. Gradient accumulation changes how many rows are in flight. Checkpointing changes how much is kept for each row.

The checkpointing scheme of [Chen et al.](https://arxiv.org/abs/1604.06174) replays almost the entire forward pass. That adds about $2N$ FLOPs per token to the usual [$6N$ training estimate](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/#flops-per-token), where $N$ is the parameter count. That is roughly one third more arithmetic in exchange for keeping one tensor per block instead of every intermediate value. [Selective recomputation](/tutorials/llm-deep-dive/numerics-and-training-stability/#activation-recomputation) replays only the parts that free the most bytes for the least work.

## Loss spikes

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#loss-spikes" data-from="The jump can come from an unusual batch" data-to="the batch and the state of the weights mattered together">What causes loss spikes, and how do you recover from one?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#loss-spikes" data-from="The first defense is gradient clipping" data-to="already has length 0.5 and passes through">How does gradient norm clipping work?</p>
</aside>

With memory under control, the main risk in a long run is instability. A **loss spike** is a sudden jump in training loss. A run can recover within a few hundred updates, settle at a worse loss or diverge.

The jump can come from an unusual batch, an excessive learning rate or logits that grow until softmax saturates, either at the output or in the attention scores. A seldom-updated parameter also poses a risk. For example, a rare token's embedding can receive a large gradient while its estimate $\hat v$ is still small, and Adam's division turns that into a large step.

The first defense is **gradient clipping**. The gradient norm is the length of the full gradient vector, and clipping caps that length at a threshold $c$ by scaling every component down by the same factor.

$$
g \leftarrow g\cdot\min\!\left(1, \frac{c}{\lVert g\rVert}\right)
$$

Here $g$ is the full gradient vector, $\lVert g\rVert$ is its length and $c$ is the clipping threshold. The [example story model](/tutorials/llm-fundamentals/#story-model) and Llama 2 both use $c=1$.

For a two-parameter model with gradient $(3,4)$, the norm is $\sqrt{9+16}=5$. Multiplying by $1/5$ gives $(0.6,0.8)$, with the same direction and length 1. By contrast, a gradient of $(0.3,0.4)$ already has length 0.5 and passes through. With Adam, clipping also limits how much one wild batch can change the running estimates.

If a spike persists, training can resume from a **checkpoint**, a saved copy of the weights, [optimizer state](/tutorials/llm-deep-dive/distributed-training-and-parallelism/#training-memory) and data position. The [PaLM](https://arxiv.org/abs/2204.02311) team restarted about 100 steps before each spike and skipped roughly 200 to 500 batches. The spikes did not return, which suggests the batch and the state of the weights mattered together.

Other fixes target instability before it reaches the loss curve. A lower peak learning rate limits step size. [Z-loss](/tutorials/llm-deep-dive/numerics-and-training-stability/#logit-growth) adds a small penalty on the log of the softmax normalizer, which keeps the output logits from drifting upward. **Query-key normalization** (QK-norm) applies a normalization such as RMSNorm to each query and key vector before their dot product, so attention scores cannot grow without bound.

![Loss spike recovery](/images/llm-fundamentals/15e-loss-spike-recovery.png)

In the schematic, the run that rolls back and sees different batches returns to the original curve, while the run that continues settles on a higher one. For a larger run, the [spike diagnosis](/tutorials/llm-deep-dive/numerics-and-training-stability/#spike-diagnosis) section shows how to distinguish a bad batch from a numerical failure using the signals logged around the jump.

## The compute budget

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#the-compute-budget" data-from="A time estimate for a run starts from the hardware" data-to="implies an MFU of about 39 percent">How would you estimate the training time for a 7B model on 2T tokens?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#the-compute-budget" data-from="Model FLOPs utilization, or MFU, is the fraction" data-to="35 to 50 percent">What is model FLOPs utilization, and what values are typical?</p>
</aside>

All of these choices run inside a fixed compute budget. Counting FLOPs estimates the work in a training run before choosing how many GPUs will share it. The [FLOPs per token](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/#flops-per-token) section of the previous chapter showed that training costs about $6N$ FLOPs per token for $N$ parameters. Over $D$ training tokens, the total is

$$
C \approx 6ND
$$

where $C$ is the total compute in FLOPs. With 11.0 million parameters and 45.4 million tokens, the [example story model](/tutorials/llm-fundamentals/#story-model) uses about $3.0\times10^{15}$ FLOPs. The estimate leaves out attention scores between tokens, which add a modest share that grows with the window length.

The story run took 1,232 seconds on an M4 Max. Dividing the compute estimate by that time gives roughly $2.4\times10^{12}$ FLOPs per second of model work.

A time estimate for a run starts from the hardware's peak rate and discounts it for communication, memory traffic and recomputation. **Model FLOPs utilization**, or [MFU](/tutorials/llm-deep-dive/distributed-training-and-parallelism/#model-flops-utilization), is the fraction of peak performance that goes into the model's $6N$ FLOPs per token. Large runs can reach 35 to 50 percent.

$$
\text{time} = \frac{C}{G\,F\,u}
$$

Here $G$ is the number of GPUs, $F$ is each GPU's peak FLOPs per second and $u$ is the MFU. A 7B model with 6.74 billion parameters trained on 2 trillion tokens needs $C\approx6\times6.74\times10^{9}\times2\times10^{12}\approx8.1\times10^{22}$ FLOPs. On 1,024 H100s at $989\times10^{12}$ dense bf16 FLOPs per second each, with 40 percent MFU:

$$
\text{time} \approx \frac{8.1\times10^{22}}{1{,}024\times989\times10^{12}\times0.40} \approx 2.0\times10^{5}\ \text{s} \approx 2.3\ \text{days}
$$

Real runs land in this range. For example, Llama 2 reported 184,320 A100 GPU-hours for its 7B model. With an A100 peak of $312\times10^{12}$ FLOPs per second, that implies an MFU of about 39 percent.

## Compute optimal scaling

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#compute-optimal-scaling" data-from="Chinchilla trained hundreds of models to completion" data-to="20 tokens per parameter">What did Chinchilla find about splitting compute between parameters and tokens?</p>
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#compute-optimal-scaling" data-from="Serving can make the smaller model worth its slightly higher loss" data-to="Llama 3 8B used about 1,875">Why train a model far past the compute-optimal token count?</p>
</aside>

The budget fixes $C$ but not how to split it. At a fixed budget, a larger model leaves room for fewer training tokens. A **scaling law** estimates the loss for each combination of model size and token count. The **compute-optimal** combination gives the lowest predicted loss at that budget.

[Chinchilla](https://arxiv.org/abs/2203.15556) trained hundreds of models to completion and found that model size and training tokens should grow together. The optimal $N$ and $D$ both scale roughly as $C^{0.5}$, so ten times more compute buys about 3.2 times more parameters and 3.2 times more tokens. That keeps the ratio near a rule of thumb of 20 tokens per parameter.

Earlier, [Kaplan et al.](https://arxiv.org/abs/2001.08361) had concluded that most extra compute should go into a larger model, with $N$ growing about as $C^{0.73}$. Their runs shared one learning-rate schedule whatever their length, so runs with fewer tokens were measured before their rate had fully decayed, which skewed the fit toward larger models.

Using the 20-to-1 ratio gives $D=20N$, so $C\approx6ND$ becomes $C\approx120N^2$. At the story model's budget, the rule suggests about 5 million parameters and 100 million tokens. The actual story run used 11 million parameters at about 4 tokens per parameter. TinyStories would need its own runs to measure where its optimum lies.

An **iso-FLOP curve** holds compute fixed and varies $N$, with $D=C/(6N)$. At the budget of a 7B model on 2 trillion tokens, a fitted Chinchilla loss curve reaches its lowest loss near 26 billion parameters and 510 billion tokens. The 7B model's predicted loss is only 0.027 nats per token higher.

![Iso flop curve](/images/llm-fundamentals/15e-iso-flop-curve.png)

<details class="cm-collapse" id="fitted-chinchilla-loss-curve">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">The fitted Chinchilla loss curve behind the iso-FLOP figure</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

[The curve in the figure](#fig-iso-flop-curve) comes from a fitted loss law.

$$
L(N,D) = E + \frac{A}{N^{0.348}} + \frac{B}{D^{0.366}}
$$

Here $L$ is predicted loss in nats per token and $E=1.817$ is the fitted floor for this web-text dataset. The two fractions estimate the loss from limited parameters and limited tokens. The constants $A=482$ and $B=2085$ come from the [Besiroglu et al.](https://arxiv.org/abs/2404.10102) replication of Chinchilla.

At $C\approx8.1\times10^{22}$ FLOPs, the fit reaches its lowest loss of 2.040 near 26 billion parameters. It predicts 2.067 for the 7B model at the same budget. At its compute-optimal ratio, the fit reaches 2.067 using about $4.3\times10^{22}$ FLOPs, roughly half the budget spent on the 7B model.

</details>

Serving can make the smaller model worth its slightly higher loss. Generating one token costs about $2N$ FLOPs, so the 26B model would cost about 3.9 times as much per generated token as the 7B model, and it would also take more memory to serve. Over about 2 trillion generated tokens, the extra serving compute would equal the 7B model's entire training budget. [Inference](/tutorials/llm-fundamentals/inference-and-decoding/) covers serving costs.

**Overtraining** means training on far more tokens per parameter than the compute-optimal ratio, accepting a slightly worse loss for the budget in exchange for a cheaper model to serve. For example, Llama 2 7B used about 297 tokens per parameter, and Llama 3 8B used about 1,875.

| Situation | Choice of size and tokens | Reason |
|---|---|---|
| Research model or one used for few requests | Near 20 tokens per parameter | Lowest loss for the training compute |
| Product serving trillions of tokens | Smaller model far past 20 tokens per parameter | Serving cost scales with $N$ and dominates |
| Unique data runs short of the budget | Repeat the data, about 4 epochs at almost no loss and up to about 16 with shrinking returns | Passes beyond about 16 epochs add almost nothing |
| Need to know the loss at several token counts | Warmup stable decay with decay branches | Each branch gives a finished checkpoint without a new run |

<details class="cm-collapse" id="emergent-abilities-and-how-they-are-measured">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Emergent abilities and how they are measured</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

An **emergent ability** appears to be absent in smaller models and present in larger ones. [Wei et al.](https://arxiv.org/abs/2206.07682) reported examples across several tasks. [Schaeffer et al.](https://arxiv.org/abs/2304.15004) showed how a scoring rule can create an apparent jump as underlying performance improves. That is a **metric artifact**.

Take a four-token answer. In a simplified example where the four tokens each have independent accuracy $p$, exact match scores the whole answer as correct with probability $p^4$. If $p$ rises from 0.6 to 0.95, exact match rises from about 0.13 to 0.81. A smooth improvement at the token level can look abrupt when measured on whole answers.

</details>

## Mid-training

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/pretraining-at-scale/#mid-training" data-from="Mid-training is a short stage near the end" data-to="during the decay phase">What is mid-training, and why run it during learning rate decay?</p>
</aside>

**Mid-training** is a short stage near the end of pretraining. It uses the same next-token loss but shifts the mixture toward selected data, such as filtered web pages, math, code and instruction-style text. It usually runs while the learning rate falls and can take a few percent to a tenth of the run's compute.

The two changes work together. Annealing the learning rate shrinks the weight updates, and the new mixture decides which examples drive those last updates. The warmup stable decay schedule from the [learning rate schedules](#learning-rate-schedules) section makes this easy, since the curated sources can get more weight during the decay phase.

Teams use mid-training for three things.

1. Targeting skills. A team gives more of the late token budget to math, code or academic text, and scores on those skills can rise sharply.
2. Extending context. [Longer windows cost more](/tutorials/llm-fundamentals/attention-and-positional-information/#quadratic-cost-and-the-key-value-cache), so a run can use short windows for most of pretraining and lengthen them in stages near the end. Each stage checks that short-context scores recover before moving on. The Deep Dive covers [long-context continued training](/tutorials/llm-deep-dive/long-context-and-document-models/#long-context-continued-training).
3. Testing candidate data. Two branches from the same checkpoint decay with and without the candidate data, sharing a token budget and learning-rate schedule, so the difference shows what the data adds.

The [example story model](/tutorials/llm-fundamentals/#story-model) keeps the same TinyStories mixture as its learning rate falls. It saves the held-out instruction stories for post-training.

<details class="cm-collapse" id="mid-training-in-olmo-2-and-llama-3">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Mid-training in OLMo 2 and Llama 3, and what reports call it</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

[OLMo 2](https://arxiv.org/abs/2501.00656) used a targeted mixture in mid-training. Its 7B model first read 3.9 trillion tokens of mostly web text. A mid-training run then drew 50 billion tokens from filtered web pages, papers, Wikipedia, instruction-style text and math, much of it synthetic. The learning rate fell linearly to zero.

The team tried three data orders and averaged the resulting weights. Altogether those runs read 150 billion tokens, about 3.7 percent of all tokens used. The average benchmark score rose from 53.0 to 62.9. The grade-school math score rose from 24.1 to 67.5. The mixture included the math benchmark's training split, so that result shows how far the targeted skill moved. It gives less evidence about general reasoning.

[Llama 3](https://arxiv.org/abs/2407.21783)'s 8B model gained 24.0 and 6.4 percent on two math benchmarks after a decay run that included math training sets. However, the same treatment helped the 405B model very little. Llama 3 also grew its context from 8K to 128K tokens in six stages over about 800 billion tokens, advancing when short-context scores recovered and the model could find a planted fact throughout the longer window. To test candidate data, it branched from an 8B checkpoint halfway through pretraining. Each branch decayed over 40 billion tokens. One spent 30 percent of those tokens on the candidate data, and the other kept the default mixture.

A **mixture schedule** changes data weights by training stage. A team can plan a switch in advance or decide after checking held-out loss and task scores. Reports also use terms such as annealing, cooldown or continued pretraining for a late change in mixture.

</details>

## Key takeaways

- Deduplication removes exact copies by hashing and near duplicates by MinHash, which estimates the Jaccard similarity of shingle sets. It cuts memorization, wasted compute and benchmark contamination. Quality classifiers then keep the most useful text.
- A data mixture sets each source's share of the token budget. Small high-quality sources are upsampled, and up to about four epochs of repeated data are nearly as good as fresh tokens.
- AdamW keeps two averages per parameter, $m$ and $v$, corrects their bias toward zero and applies weight decay directly to the weights. Its first step has size $\eta$ whatever the gradient, which is why the learning rate warms up before a cosine or warmup-stable-decay schedule brings it down.
- Larger batches allow roughly proportionally larger learning rates up to the critical batch size. Gradient accumulation builds a large batch from small microbatches.
- fp16 needs loss scaling because its exponent range is narrow, while bf16 has fp32's range. Master weights stay in fp32 because small updates round away in bf16.
- AdamW mixed-precision training takes about 16 bytes per parameter (2 + 2 + 4 + 4 + 4), so a 7B model needs about 108 GB before activations. Activation checkpointing saves activation memory for about one third more compute.
- Loss spikes come from bad batches, large steps and growing logits. Clipping, rollback with skipped batches, a lower learning rate, z-loss and QK-norm contain them.
- Training compute is $C\approx6ND$, and time is $C$ divided by GPUs × peak × MFU. Chinchilla scales $N$ and $D$ together as $C^{0.5}$, about 20 tokens per parameter, but teams overtrain smaller models because they are cheaper to serve.

A base model continues documents fluently, but it does not yet follow instructions or prefer a good answer over a merely plausible one. Mid-training moves the mixture toward instruction-style text but keeps the same next-token loss on whole documents; changing the training signal itself is the job of post-training.

---

**Related**: [Parallelism](/tutorials/llm-deep-dive/distributed-training-and-parallelism/) · [Numerics and Stability](/tutorials/llm-deep-dive/numerics-and-training-stability/) · [Domain Adaptation](/tutorials/llm-deep-dive/domain-adaptation-and-fine-tuning/)
