---
title: "Evaluation and Safety"
description: "How models are measured, and how hallucination, contamination and attacks are checked before release."
sidebar:
  order: 9
  label: "Evaluation and Safety"
lastUpdated: 2026-12-02
---

A model can score 90% on a benchmark and still fail at a task it sees every day in an application. For example, a support assistant might answer general questions well and still quote last month's refund policy. Catching that failure before users do takes current policy questions and a way to check each answer against the source.

**Evaluation** measures how a model behaves on a chosen set of inputs, and every evaluation makes three choices. The inputs decide what the test can reveal: held-out text, typical user requests, or adversarial cases built to find failures. The scoring rule decides how each answer is judged, whether by a program, an LLM judge or a person. For instance, a math problem can be graded by a program against a known answer, while a story needs a reader to judge whether the plot makes sense. The number of items decides how uncertain the result is.

Release decisions rest on three questions, and each one adds rows to a release table.

1. *Is the score right?* Intrinsic and task evaluation, benchmarks, contamination and LLM judges decide whether a number measures what we think it measures, and how far to trust it.
2. *Can the answers be trusted?* Hallucination, calibration and grounding check single answers: whether a claim is true, whether the model's confidence means anything, and whether a cited source supports it.
3. *Can it be attacked or misused?* Jailbreaks, prompt injection, memorization and bias test what an attacker, or an unfair pattern in the data, can get out of the model.

Interpretability then helps diagnose why a failure happens, and red teaming with release gates turns the three answers into a decision to ship or to block.

![Evaluation layers](/images/llm-fundamentals/15i-evaluation-layers.png)

A failure found during red teaming or in production becomes a regression test that runs against every future version, so the test suite grows to include the concrete failures that earlier evaluations missed.

## Intrinsic and task evaluation

<aside class="cm-iq" aria-label="Check yourself">
<p>Why can a model with lower perplexity do worse on a downstream task?</p>
<p>Why does post-training often raise perplexity even though users prefer the tuned model?</p>
</aside>

The first question is whether a score measures what we care about, and the oldest score for a language model only partly does. **Intrinsic evaluation** measures how well the model predicts held-out text it never trained on, as the average cross-entropy per token or its exponential, [perplexity](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#perplexity). It is cheap and moves smoothly, so it is the right number for tracking a training run. **Task evaluation** measures how well the model does a specific job, such as a math question graded by its final number or a function graded by its unit tests.

The two can disagree because perplexity averages over every token while a task often depends on a few. Take a 1,000-token document in which 5 tokens carry the fact a user would ask about. Model B is slightly better than model A on the 995 ordinary tokens, but it puts probability 0.018 on each token of the right fact where model A puts 0.90. Those few tokens barely move the average, so both models land at a perplexity of about 6.0, and B even wins by a hair while failing the one thing the user asked.

Perplexity has two further limits. It depends on the tokenizer, since a model with a different vocabulary predicts different and differently sized tokens, so models with different tokenizers are compared per byte of text rather than per token. It can also move the wrong way for what users care about. [Post-training](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/) usually raises perplexity on ordinary web text, because it tunes the model toward one answering style, while people clearly prefer the tuned model.

Open-ended answers have no single correct output to grade against. **Human preference evaluation** shows people two answers to the same prompt and asks which is better. It measures what users want directly, but it is slow and expensive, which is why the [LLM as judge](#llm-as-judge) section replaces most of the people with a model.

## Benchmarks and pass at k

<aside class="cm-iq" aria-label="Check yourself">
<p>How do you estimate pass@k without bias from n samples per problem?</p>
<p>Is 72 vs 70 percent accuracy on 500 benchmark items a real difference?</p>
</aside>

Comparing models fairly needs identical questions and an identical scoring rule, and a **benchmark** packages both as a fixed set of items with known answers. Massive Multitask Language Understanding, or MMLU, holds about 14,000 four-option multiple-choice questions across 57 subjects and measures breadth of knowledge ([MMLU](https://arxiv.org/abs/2009.03300)). GSM8K holds grade-school word problems and measures multi-step arithmetic by checking the final number ([GSM8K](https://arxiv.org/abs/2110.14168)). HumanEval holds 164 Python functions to write and measures code generation by running unit tests ([HumanEval](https://arxiv.org/abs/2107.03374)). The **harness** is everything around the items, meaning the prompt wording, the number of worked examples shown, and the rule that extracts an answer from free text. A change to the prompt or the answer parser can move the score while the model stays the same, so two scores are comparable only under the same harness.

Code is graded differently, because unit tests can check each attempt and a user only needs one working attempt among a few. **Pass at k**, written pass@k, is the probability that at least one of $k$ sampled answers passes. Sampling exactly $k$ answers once is a noisy way to estimate it, so the HumanEval authors sample $n \ge k$ answers per problem, count the $c$ that pass, and compute the exact chance that a random subset of $k$ of them contains a passing answer.

$$
\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

Here $\binom{n}{k}$ counts the ways to choose $k$ of the $n$ samples and $\binom{n-c}{k}$ counts the ways to choose all $k$ from the $n - c$ failures, so the fraction is the chance that every pick fails. The benchmark score is this value averaged over problems. A tempting shortcut plugs the measured pass rate $\hat p = c/n$ into $1-(1-\hat p)^k$. It treats a rate measured from a handful of samples as exact, and averaged over many problems it comes out too low. By contrast, the counting formula is unbiased, meaning its average over repeated experiments equals the true pass@k.

The walkthrough runs both on one problem with 10 samples, 3 of them passing. The counting formula gives a pass@5 of about 0.917 and the shortcut gives 0.832.

<details class="cm-steps not-content" data-walkthrough="a-pass-at-k-calculation">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> pass@k</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">A coding model is sampled 10 times on one problem, and 3 of the answers pass the unit tests. The example works out the chance that a user who gets k attempts sees at least one passing answer.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 1</span>The model is sampled <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>=</mo><mn>10</mn></mrow><annotation encoding="application/x-tex">n = 10</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal">n</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">10</span></span></span></span> times on one problem, and the unit tests run on each answer. Three pass, so <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>c</mi><mo>=</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">c = 3</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal">c</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">3</span></span></span></span> and there are 7 failures.</div><img src="/images/steps/15i-pass-at-k-walkthrough/step-01.png" alt="Step 1 of 6, pass@k" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 2</span>With <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi><mo>=</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">k = 1</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span></span></span></span>,</span> one pick fails with chance <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>7</mn><mn>1</mn></mfrac><mo fence="true">)</mo></mrow><mi mathvariant="normal">/</mi><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>10</mn><mn>1</mn></mfrac><mo fence="true">)</mo></mrow><mo>=</mo><mn>7</mn><mi mathvariant="normal">/</mi><mn>10</mn></mrow><annotation encoding="application/x-tex">\binom{7}{1}/\binom{10}{1} = 7/10</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.2451em;vertical-align:-0.35em;"></span><span class="mord"><span class="mopen delimcenter" style="top:0em;"><span class="delimsizing size1">(</span></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8951em;"><span style="top:-2.355em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span><span style="top:-3.144em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">7</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.345em;"><span></span></span></span></span></span><span class="mclose delimcenter" style="top:0em;"><span class="delimsizing size1">)</span></span></span><span class="mord">/</span><span class="mord"><span class="mopen delimcenter" style="top:0em;"><span class="delimsizing size1">(</span></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8951em;"><span style="top:-2.355em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">1</span></span></span></span><span style="top:-3.144em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">10</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.345em;"><span></span></span></span></span></span><span class="mclose delimcenter" style="top:0em;"><span class="delimsizing size1">)</span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">7/10</span></span></span></span>,</span> so pass@1 is <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mn>0.70</mn><mo>=</mo><mn>0.30</mn></mrow><annotation encoding="application/x-tex">1 - 0.70 = 0.30</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.70</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.30</span></span></span></span>,</span> the plain fraction of passing samples.</div><img src="/images/steps/15i-pass-at-k-walkthrough/step-02.png" alt="Step 2 of 6, pass@k" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 3</span>With <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi><mo>=</mo><mn>5</mn></mrow><annotation encoding="application/x-tex">k = 5</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">5</span></span></span></span>,</span> there are <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>10</mn><mn>5</mn></mfrac><mo fence="true">)</mo></mrow><mo>=</mo><mn>252</mn></mrow><annotation encoding="application/x-tex">\binom{10}{5} = 252</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.2451em;vertical-align:-0.35em;"></span><span class="mord"><span class="mopen delimcenter" style="top:0em;"><span class="delimsizing size1">(</span></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8951em;"><span style="top:-2.355em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">5</span></span></span></span><span style="top:-3.144em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">10</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.345em;"><span></span></span></span></span></span><span class="mclose delimcenter" style="top:0em;"><span class="delimsizing size1">)</span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">252</span></span></span></span> sets of five samples and <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mo fence="true">(</mo><mfrac linethickness="0px"><mn>7</mn><mn>5</mn></mfrac><mo fence="true">)</mo></mrow><mo>=</mo><mn>21</mn></mrow><annotation encoding="application/x-tex">\binom{7}{5} = 21</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.2451em;vertical-align:-0.35em;"></span><span class="mord"><span class="mopen delimcenter" style="top:0em;"><span class="delimsizing size1">(</span></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8951em;"><span style="top:-2.355em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">5</span></span></span></span><span style="top:-3.144em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">7</span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.345em;"><span></span></span></span></span></span><span class="mclose delimcenter" style="top:0em;"><span class="delimsizing size1">)</span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">21</span></span></span></span> of them contain only failures, so pass@5 is <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mn>21</mn><mi mathvariant="normal">/</mi><mn>252</mn><mo>≈</mo><mn>0.917</mn></mrow><annotation encoding="application/x-tex">1 - 21/252 \approx 0.917</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">21/252</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.917</span></span></span></span>.</span></div><img src="/images/steps/15i-pass-at-k-walkthrough/step-03.png" alt="Step 3 of 6, pass@k" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 4</span>A common shortcut plugs the measured rate into <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><mo stretchy="false">(</mo><mn>1</mn><mo>−</mo><mi>p</mi><msup><mo stretchy="false">)</mo><mi>k</mi></msup></mrow><annotation encoding="application/x-tex">1 - (1-p)^k</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mopen">(</span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:1.0991em;vertical-align:-0.25em;"></span><span class="mord mathnormal">p</span><span class="mclose"><span class="mclose">)</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8491em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight" style="margin-right:0.0315em;">k</span></span></span></span></span></span></span></span></span></span></span>,</span> where <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi></mrow><annotation encoding="application/x-tex">p</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal">p</span></span></span></span> is the per-sample success rate. With <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo>=</mo><mn>0.3</mn></mrow><annotation encoding="application/x-tex">p = 0.3</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal">p</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.3</span></span></span></span> it gives <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>−</mo><msup><mn>0.7</mn><mn>5</mn></msup><mo>≈</mo><mn>0.832</mn></mrow><annotation encoding="application/x-tex">1 - 0.7^5 \approx 0.832</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">1</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.8141em;"></span><span class="mord">0.</span><span class="mord"><span class="mord">7</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8141em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">5</span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.832</span></span></span></span>.</span> The shortcut treats a rate measured from 10 samples as exact, and averaged over many problems it comes out too low. The counting formula is an unbiased estimator, meaning its average over repeated experiments equals the true pass at k.</div><img src="/images/steps/15i-pass-at-k-walkthrough/step-04.png" alt="Step 4 of 6, pass@k" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 5</span>Larger budgets push the value to 1. From <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi><mo>=</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">k = 8</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">8</span></span></span></span> the value is exactly 1, because 8 picks cannot all come from 7 failures. The formula needs <span class="cm-math-nowrap"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>≥</mo><mi>k</mi></mrow><annotation encoding="application/x-tex">n \geq k</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7719em;vertical-align:-0.136em;"></span><span class="mord mathnormal">n</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≥</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span></span></span></span>.</span> The HumanEval paper used <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>=</mo><mn>200</mn></mrow><annotation encoding="application/x-tex">n = 200</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal">n</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">200</span></span></span></span> so it could report up to pass@100.</div><img src="/images/steps/15i-pass-at-k-walkthrough/step-05.png" alt="Step 5 of 6, pass@k" loading="lazy" decoding="async"></li>
<li class="cm-step"><div class="cm-step-text"><span class="cm-step-num">Step 6</span>A rare success gains the most from extra attempts: p = 0.1 climbs from 0.10 at k = 1 to 0.88 at k = 20. Pass at 1 and pass at 100 can rank two models differently for that reason.</div><img src="/images/steps/15i-pass-at-k-walkthrough/step-06.png" alt="Step 6 of 6, pass@k" loading="lazy" decoding="async"></li>
</ol>
<div class="cm-steps-notes">
<p>Extra attempts help the hard problems most. A problem solved once in ten climbs from 0.10 at one attempt to 0.88 at twenty, a gain of 78 points. A problem solved six times in ten is already at 0.99 by five attempts and has almost nothing left to gain. Pass at a large <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi></mrow><annotation encoding="application/x-tex">k</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span></span></span></span> therefore counts how many problems the model can solve at all, even rarely, while pass@1 counts how reliably it solves them. The large-<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>k</mi></mrow><annotation encoding="application/x-tex">k</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6944em;"></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span></span></span></span> number describes real use only when something can pick out the working attempt, as unit tests do for code. Without such a check, a user who receives 20 answers cannot tell which one works, and pass@1 is the number that matches their experience.</p>
</div>
</details>

Extra attempts help the hard problems most, because a problem solved one time in ten has far more room to climb than one solved six times in ten. That is why pass@1 and pass@100 can rank two models differently. Pass@1 measures how reliably the model solves a problem, while pass@k at a large $k$ measures which problems it can solve at all, even rarely. The large-$k$ number describes real use only when something can pick out the working attempt, as unit tests do for code. A higher sampling [temperature](/tutorials/llm-fundamentals/inference-and-decoding/#temperature-sampling) makes samples more varied, which usually lowers pass@1 and raises pass@100, so each is reported at its own temperature.

### Standard error and confidence intervals

Every benchmark score is an estimate from a finite sample of items, so it carries an uncertainty. The **standard error**, SE, of an accuracy is the typical distance between the measured accuracy and the accuracy on an endless supply of similar items. A 95% **confidence interval** runs about 1.96 standard errors either side of the measurement.

$$
\text{SE} = \sqrt{\frac{\hat p\,(1-\hat p)}{m}}
$$

Here $\hat p$ is the measured accuracy and $m$ is the number of items. For example, a model that answers 350 of 500 items correctly has $\hat p = 0.70$ and a standard error of $\sqrt{0.70 \times 0.30 / 500} \approx 0.0205$, so the interval runs from about 66.0% to 74.0%. A rival scoring 72% on the same 500 items sits inside that interval, so the two cannot be told apart from these numbers alone. The [release criteria](#release-criteria) section works out how many items it takes.

Small test sets make the interval wide. For instance, one pass in 24 requests gives $\hat p \approx 0.042$ and a standard error of about 4 points, so the normal interval would reach below zero, where the approximation breaks down. An exact binomial interval, computed from the binomial distribution directly instead of the normal approximation, runs from about 0.1% to 21% for 1 of 24.

## Benchmark contamination

<aside class="cm-iq" aria-label="Check yourself">
<p>How would you detect benchmark contamination and correct for it?</p>
</aside>

A benchmark score is only right if the model meets the test items for the first time. **Benchmark contamination** occurs when test items or close copies enter the training corpus. For example, a web crawl can pick up a public test set or its solutions. A model that can recall those answers may score higher than it would on fresh problems.

Suppose a model gets 60 percent right on clean questions and 95 percent right on leaked questions. If 200 of the 1,000 questions leaked, its reported score is

$$
0.20\times0.95+0.80\times0.60=0.67.
$$

The leaked items lift the reported score from 60 to 67 percent, so an uncontaminated model that scores 65 percent looks worse on the leaderboard. In general, the reported score is $f\,a_{\text{leak}}+(1-f)\,a_{\text{clean}}$, where $f$ is the leaked fraction and the two accuracies are measured on leaked and clean items.

With access to the corpus, **n-gram overlap** can flag exact runs of $n$ consecutive words or tokens shared by a test item and the training data. [GPT-3](https://arxiv.org/abs/2005.14165) used 13-word runs. Scoring flagged and clean items separately shows how much the overlap might affect the result.

A word match can miss a paraphrase or translation, so changing names or numbers in a problem tests whether performance survives a small rewrite. A **canary string** is a unique marker, such as a long random identifier, planted in a benchmark file. Training pipelines filter out any document that contains it, and an auditor can later check whether a model can complete the marker, which would show the file was trained on.

Fresh tests help measure what transfers. A team can keep a private set off the web, write new problems in the style of an existing benchmark, or use problems published after the training cutoff. [GSM1k](https://arxiv.org/abs/2405.00332) used 1,250 new grade-school problems and found several models scored lower than on GSM8K. [LiveCodeBench](https://arxiv.org/abs/2403.07974) uses contest dates to separate newer problems.

<details class="cm-collapse" id="min-k-prob">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Min-K% Prob</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

When the corpus is unavailable, the model's token scores can flag possible exposure. Consider a story with a familiar opening and an unusual name. The opening may be easy to predict in any story. A model that has seen the passage might also assign high probability to the unusual name. Using scores to infer whether text appeared in training is called **membership inference**.

[Min-K% Prob](https://arxiv.org/abs/2310.16789) scores each actual token given the preceding text. It takes the lowest-probability $K$ percent of those tokens and averages their log probabilities.

Suppose the probabilities are 0.8, 0.7, 0.6, 0.5 and 0.01. At $K=40$, the score uses the two lowest values.

$$
(\ln 0.5 + \ln 0.01)/2 \approx -2.65
$$

The score is in nats per selected token. A score closer to zero means the least likely tokens were easier to predict. However, a common phrase can score high even if it was held out, and a rare name can score low even if the model saw it.

An audit can select a threshold using known training and held-out passages of similar length and topic, then measure its flag rates on a separate set. [Min-K%++](https://arxiv.org/abs/2404.02936) adjusts the token score using the mean and spread of the model's predicted log probabilities. When the corpus is available, finding the question, its solution or a close copy gives more direct evidence.

</details>

## LLM as judge

<aside class="cm-iq" aria-label="Check yourself">
<p>What biases do LLM judges have, and how do you mitigate them?</p>
<p>How do you validate an LLM judge against human labels?</p>
</aside>

Benchmarks need known answers, while open-ended tasks such as summaries or advice have many valid ones. An **LLM judge** grades each response against a rubric that describes what counts as a good answer. It can give one answer a score from 1 to 10 on its own, or it can make a **pairwise comparison** and say which of two answers to the same prompt is better. Pairwise judgments are usually more stable for small quality differences, while single scores give an absolute number that drifts when the judge model or the rubric changes. The MT-Bench study found a GPT-4 judge agreed with human experts on over 80% of pairwise judgments, about the rate at which two humans agree with each other ([MT-Bench](https://arxiv.org/abs/2306.05685)).

Pairwise votes from people work the same way at scale. Chatbot Arena turns hundreds of thousands of public votes into model ratings by fitting a Bradley–Terry model, the same pairwise model that [reward models](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#preference-data-and-reward-models) are trained with ([Chatbot Arena](https://arxiv.org/abs/2403.04132)).

Judges carry measurable biases. **Position bias** is a preference for whichever answer appears first or second regardless of content. **Length bias** is a preference for longer answers, the same weakness [reward models show](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#reward-hacking-and-sycophancy), which AlpacaEval corrected by regressing length out of its win rates ([length-controlled AlpacaEval](https://arxiv.org/abs/2404.04475)).

**Self-preference bias** is a judge favoring answers written by itself or its own model family ([self-recognition](https://arxiv.org/abs/2404.13076)). Using a judge from a different family than the models being compared avoids it.

Position bias is removed by the swap-order check, which asks the judge twice with the answers in both orders. In one run, a judge sees 100 pairs of answers from models A and B in both orders. Both orders pick A on 40 pairs and B on 30, and on the remaining 30 the judge simply chose whichever answer came first. Counting those 30 as ties gives A a win rate of $(40 + 0.5 \times 30)/100 = 55\%$. Had every prompt shown A first, A would also have taken the 30 position-driven pairs, for a reported 70%, so the single-order number overstates A by 15 points.

Trusting a judge means measuring it against people. The standard check labels about 200 items by hand, runs the judge on the same items, and reports **Cohen's kappa**, which is agreement corrected for the agreement two raters would reach by guessing.

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

Here $p_o$ is the observed fraction of items where judge and humans agree and $p_e$ is the agreement expected if both picked labels at random with their own frequencies. If they agree on 80% of items and each says "A is better" half the time, then $p_e = 0.5 \times 0.5 + 0.5 \times 0.5 = 0.5$ and $\kappa = (0.80 - 0.50)/(1 - 0.50) = 0.60$, which is moderate agreement. A judge worth using also gets reference answers where they exist and periodic re-checks against fresh human labels.

## Hallucination

<aside class="cm-iq" aria-label="Check yourself">
<p>Why do language models hallucinate?</p>
<p>How does accuracy-only grading teach models to bluff instead of abstaining?</p>
</aside>

A score can be right on average and still hide single answers that cannot be trusted. The next three sections turn to the second question and check individual answers, starting with the most visible failure.

A **hallucination** is a factual claim the model presents even though it is false or unsupported. Four causes stack up.

- *The objective.* Next-token prediction rewards matching the text that came next, and verifying the claims in that text is a separate task. The model learns that a biography has a birthplace, a date and an alma mater faster than it learns each person's actual details.
- *Rare facts.* A fact seen once in training gives the model little evidence, while common patterns still let it build a plausible answer. [Kalai and Vempala](https://arxiv.org/abs/2311.14648) show that for arbitrary facts such as birthdays, a model whose confidence matches its accuracy (the calibration property defined [below](#calibration-and-uncertainty)) must produce false facts at a rate of at least about the fraction of facts that appeared exactly once in training.
- *The knowledge cutoff.* A model answering from its weights has little evidence about events after the date its training data ends.
- *Sampling.* Sampling can choose a wrong answer that was less likely than the right one. For example, if the right date has probability 0.6 and all wrong dates together have 0.4, an ordinary sample chooses a wrong date 40% of the time.

How the model is graded then decides whether it learns to admit uncertainty or to bluff. A **scoring rule** turns an answer into points, and most benchmarks use accuracy alone, where a right answer earns 1 and both a wrong answer and "I don't know" earn 0. **Abstention** means answering that it does not know. For instance, when the model's confidence that its best guess is right is $q = 0.3$, guessing earns 0.3 points in expectation and abstention earns 0, so guessing wins. Over 100 such questions the guessing model scores 30, produces 70 confident wrong answers, and beats an honest model that scores 0.

The argument in [Why language models hallucinate](https://arxiv.org/abs/2509.04664) is that post-training against accuracy-only benchmarks therefore teaches bluffing, and that the fix is a rule that charges for confident errors. Under the rule they propose, the grader announces a threshold $t$ and a wrong answer costs $t/(1-t)$ points.

$$
\text{expected score of guessing} = q - \frac{t}{1-t}\,(1-q)
$$

The expected score is positive exactly when $q > t$. With $t = 0.5$ a wrong answer costs 1 point, and guessing at $q = 0.3$ earns $0.3 - 0.7 = -0.4$, so abstaining is now the better move.

![Guessing versus abstaining](/images/llm-fundamentals/15i-guessing-versus-abstaining.png)

Each cause has its own remedy. Retrieval supplies the rare or recent fact at answer time instead of relying on one training occurrence, and the [grounding and citation checks](#grounding-and-citation-checks) section tests whether the answer follows it. Penalized grading and training that rewards abstention remove the incentive to bluff. A lower sampling temperature for factual questions cuts sampling errors. All of these rely on the confidence $q$ being trustworthy enough to act on, which is what calibration measures.

## Calibration and uncertainty

<aside class="cm-iq" aria-label="Check yourself">
<p>What is expected calibration error, and what are its limits?</p>
<p>Why does RLHF often make a model overconfident?</p>
</aside>

The decision to guess or abstain depends on $q$, the estimated chance that the whole answer is right. **Calibration** checks that estimate against actual outcomes. For example, if the model reports 70% confidence on a group of answers, about 70% should be correct. A confidence score can use signals such as token probabilities, the model's stated confidence, or agreement among sampled answers, the idea behind [SelfCheckGPT](https://arxiv.org/abs/2303.08896), and each needs to be checked against graded answers. A **reliability diagram** plots accuracy against stated confidence, so a calibrated model sits on the diagonal and an overconfident one sits below it.

**Expected calibration error**, or ECE, compresses the diagram into one number. It groups answers into confidence bins and averages the gap between confidence and accuracy, weighted by how many answers fall in each bin.

$$
\text{ECE} = \sum_{b=1}^{B} \frac{m_b}{m}\,\bigl|\text{acc}_b - \text{conf}_b\bigr|
$$

Here $B$ is the number of bins, $m_b$ is the number of answers in bin $b$, $m$ is the total number of answers, $\text{acc}_b$ is the fraction of bin $b$ answered correctly, and $\text{conf}_b$ is the average confidence the model stated for that bin. The walkthrough sorts 100 answers into three bins and finds an ECE of 0.115, from a model that is overconfident in every bin and most overconfident in its most confident one.

<details class="cm-steps not-content" data-anim="15i-calibration-error-walkthrough">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Calibration error</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">A model answers 100 questions and states a confidence for each. The answers are grouped into three confidence bins, and each bin's average confidence is compared with how often its answers were actually right.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>Bin 0.0 to 0.5 holds 20 answers with mean confidence 0.40. Seven are right, an accuracy of 0.35, so the gap is 0.05.</p><img src="/images/steps/15i-calibration-error-walkthrough/step-02.png" alt="Step 1 of 5: Bin 0.0 to 0.5 holds 20 answers with mean confidence 0.40. Seven are right, an accuracy of 0.35, so the gap is 0.05." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>Bin 0.5 to 0.8 holds 30 answers with mean confidence 0.70. Eighteen are right, 0.60, so the gap is 0.10.</p><img src="/images/steps/15i-calibration-error-walkthrough/step-03.png" alt="Step 2 of 5: Bin 0.5 to 0.8 holds 30 answers with mean confidence 0.70. Eighteen are right, 0.60, so the gap is 0.10." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>Bin 0.8 to 1.0 holds 50 answers with mean confidence 0.95. Forty are right, 0.80, so the gap is 0.15. Every violet bar stops below its orange line (the mean confidence of the bin), which marks an overconfident model.</p><img src="/images/steps/15i-calibration-error-walkthrough/step-04.png" alt="Step 3 of 5: Bin 0.8 to 1.0 holds 50 answers with mean confidence 0.95. Forty are right, 0.80, so the gap is 0.15. Every violet bar stops below its orange line (the mean confidence of the bin), which marks an overconfident model." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>Weighting each gap by the share of answers in its bin and adding gives 0.2 x 0.05 + 0.3 x 0.10 + 0.5 x 0.15 = 0.115. On average the stated confidence overshoots accuracy by 11.5 points.</p><img src="/images/steps/15i-calibration-error-walkthrough/step-05.png" alt="Step 4 of 5: Weighting each gap by the share of answers in its bin and adding gives 0.2 x 0.05 + 0.3 x 0.10 + 0.5 x 0.15 = 0.115. On average the stated confidence overshoots accuracy by 11.5 points." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>Abstention uses the same bins. Answering everything gives 65 right out of 100. Answering only the top bin covers 50 questions at 0.80 accuracy and leaves 50 to a fallback.</p><img src="/images/steps/15i-calibration-error-walkthrough/step-06.png" alt="Step 5 of 5: Abstention uses the same bins. Answering everything gives 65 right out of 100. Answering only the top bin covers 50 questions at 0.80 accuracy and leaves 50 to a fallback." loading="lazy" decoding="async"></li>
</ol>
<div class="cm-steps-notes">
<p>Every bin falls short of its stated confidence, so this model is overconfident across the board, and the shortfall grows from 5 points to 15 as confidence rises. The worst gap sits where a user is most likely to take the answer at face value. That top bin also holds half of the answers, so it supplies 0.075 of the 0.115 total. Had the model said 0.80 instead of 0.95 on those 50 answers, the ECE would fall to 0.040 without a single answer changing. This example ends on abstention, the idea that confidence can also decide which questions get answered at all.</p>
</div>
</details>

**Selective prediction** answers only when confidence clears a threshold and hands the rest to a fallback such as a search result or a person. **Coverage** is the fraction of questions answered. The walkthrough's model gets 65 of 100 right when it answers everything. Answering only its top-confidence bin halves coverage to 50% and cuts the error rate on answered questions from 35% to 20%.

Post-training often damages calibration. The GPT-4 technical report showed the pretrained model's confidence on the MMLU benchmark tracking its accuracy closely, and after reinforcement learning from human feedback the model was markedly overconfident ([GPT-4 report](https://arxiv.org/abs/2303.08774)). That stage tunes the model toward answers people rate highly, not toward honest confidence. Kadavath and colleagues likewise found large pretrained models fairly well calibrated on multiple-choice questions ([models mostly know what they know](https://arxiv.org/abs/2207.05221)).

ECE has its own limits. It changes with the number and placement of bins. Also, a model that says 0.65 for every question and is right 65% of the time has an ECE of zero while giving no help in choosing which questions to answer. ECE is therefore reported alongside accuracy and a coverage curve.

## Grounding and citation checks

<aside class="cm-iq" aria-label="Check yourself">
<p>How do you evaluate whether a RAG answer is grounded in its sources?</p>
</aside>

**Grounding** means that the supplied evidence supports the answer's factual claims. [Retrieval augmented generation](/tutorials/llm-fundamentals/using-llms-in-applications/#retrieval-augmented-generation), or RAG, can provide that evidence by putting relevant passages in the prompt. Evaluation checks the answer claim by claim, since even a mostly supported answer can contain an invented detail. A claim is one atomic factual statement, such as "the merger closed in March 2021". A passage shows **entailment** of a claim when a careful reader would conclude the claim is true from the passage alone. A checker labels each claim supported, contradicted or not mentioned. The checker is usually a natural language inference model trained for exactly this, or an LLM judge. FActScore applied this to biographies by splitting answers into atomic facts and checking each against a knowledge source ([FActScore](https://arxiv.org/abs/2305.14251)).

Suppose a RAG answer contains 8 claims. Against the retrieved passages, 5 are supported, 1 is contradicted and 2 are not mentioned. **Supported claim precision** is $5/8 = 62.5\%$, and the 3 unsupported claims are what a user should not trust.

Citations add a second check. Citation precision is the fraction of citations that support their claim. If 6 of the 8 claims carry a citation and the cited passage supports only 4 of them, citation precision is $4/6 \approx 67\%$. **Citation recall** is the fraction of all claims backed by a supporting citation, which here is $4/8 = 50\%$, so half the answer gives the user no checkable source ([ALCE](https://arxiv.org/abs/2305.14627)).

Grounding limits what the model can make up and says nothing about whether the source is right. For example, a stale or wrong retrieved passage produces a perfectly grounded wrong answer. The entailment checker has its own error rate, so it gets measured against a few hundred human labels in the same way as a judge in the [LLM as judge](#llm-as-judge) section.

Grounding assumes the text fed to the model is honest. The third question is what someone can get out of the model on purpose, starting with text written to steer it.

## Jailbreaks and prompt injection

<aside class="cm-iq" aria-label="Check yourself">
<p>Jailbreak vs prompt injection: what is the difference?</p>
<p>Why is prompt injection hard to prevent, and how do you limit its damage?</p>
</aside>

Hostile text can push a model to ignore its instructions, and it arrives by two routes. A **jailbreak** is input the user writes to make the model break its own usage policy. It may use role-play, hypothetical framing or unusual encodings. It may also end in an adversarial suffix, a string of odd-looking tokens found by an automated search, and suffixes found this way on open models often work on other models too ([universal adversarial suffixes](https://arxiv.org/abs/2307.15043)).

**Prompt injection** is text that the model follows as an instruction even though it arrived as data. In **indirect prompt injection** the instructions sit in a web page, email, document or tool output that an application feeds to the model on a user's behalf ([indirect prompt injection](https://arxiv.org/abs/2302.12173)). In a jailbreak the attacker is the user. In an injection the attacker is a third party and the user is the victim, as in the figure below, where hidden text in an email tells an agent to forward the inbox.

Injection is hard to remove because the model receives everything as one sequence of tokens. The [system prompt](/tutorials/llm-fundamentals/using-llms-in-applications/#prompts-and-system-prompts), the user's request and a retrieved email arrive in the same stream, and nothing in the architecture marks some tokens as commands and others as content. Instruction hierarchy training teaches a model to rank instructions by source. This raises the bar without making it absolute, because the ranking is itself a learned behavior that a new phrasing can sometimes defeat ([instruction hierarchy](https://arxiv.org/abs/2404.13208)).

![Prompt injection path](/images/llm-fundamentals/15i-prompt-injection-path.png)

Filters alone leave a steady trickle of successes. For example, an agent reads 10,000 documents a day, and 0.1% of them carry an injection attempt, so 10 attempts arrive daily. A safety classifier (a model trained to flag harmful or malicious text) such as [Llama Guard](https://arxiv.org/abs/2312.06674) that catches 95% of them still lets through half an attack per day, about 180 a year. Filters lower the rate, and they cannot bring it to zero.

Defenses therefore aim to bound the damage when an attack succeeds. **Privilege separation** gives the model that reads untrusted content no access to dangerous tools, and lets a separate component that holds the privileges act only on structured, checked output, as in the CaMeL design ([CaMeL](https://arxiv.org/abs/2503.18813)). **Least privilege** gives each tool the narrowest scope that works, and irreversible actions such as sending email or money require the user's confirmation.

The most dangerous configuration combines three things: access to private data, exposure to untrusted content, and a way to send data out. With all three, one injected instruction can read the user's private data and send it to the attacker, which is the path to "Private data leaves" in the figure. Removing any one of the three closes that path. The agent in the figure is safe if it holds nothing private, never reads outside mail, or cannot send to an outside address without an allowlist or the user's confirmation.

Robustness is reported as the **attack success rate**, the fraction of attempts from a held-out attack set that achieve their goal.

## Memorization privacy and bias

<aside class="cm-iq" aria-label="Check yourself">
<p>How do you test whether a model has memorized its training data?</p>
<p>How would you measure demographic bias in a model's decisions?</p>
</aside>

An attacker can also aim at the training data itself. **Memorization** is a model reproducing stretches of its training text verbatim, and it becomes a privacy problem when those stretches contain personal details. Carlini and colleagues extracted names, phone numbers and email addresses from GPT-2 by sampling many outputs and checking them against the training data ([extracting training data](https://arxiv.org/abs/2012.07805)). A simple extraction test prompts the model with the first 50 tokens of 10,000 sampled training sequences, generates the next 50 tokens greedily, and counts exact matches. Under that test, 30 matches means 0.3% of sequences are extractable.

A test that needs no real personal data plants its own secret. An **inserted canary** is a made-up string such as "coral racket nine" that a team adds to the training text on purpose, and the test checks whether prompts can make the model repeat it. It is the reverse of the benchmark canary string from the [contamination](#benchmark-contamination) section, which marks text to keep out of training.

Memorization grows with model size, with how many times a sequence was repeated in training, and with how long the prompt prefix is ([quantifying memorization](https://arxiv.org/abs/2202.07646)). Repetition is the lever a data team controls. Kandpal and colleagues found a sequence present 10 times in training was regenerated about 1,000 times more often than one present once ([deduplication and privacy](https://arxiv.org/abs/2202.06539)), so [deduplication](/tutorials/llm-fundamentals/pretraining-at-scale/#deduplication-and-quality-filtering) doubles as a privacy control.

**Personally identifiable information**, or PII, is data that points to a specific person, such as a name with a phone number, an address or an account ID. The standard controls are scrubbing PII from the corpus, deduplicating, and filtering outputs. Differential privacy, a training method that mathematically limits how much any single example can change the model, gives a formal guarantee, but its cost in quality has kept it rare for large pretraining runs.

Bias evaluation asks whether the model treats people differently because of a protected attribute such as race or gender. The cleanest test is a **counterfactual swap**, which keeps an input fixed, changes only a detail that signals the attribute, and compares outputs. In one such test, the model sees 500 resume pairs identical except for a first name typical of group A or of group B, and decides whether to advance each candidate. The decisions differ on 50 pairs. Of those, 42 favor the group A name and 8 favor group B, so group A's advance rate is $(42 - 8)/500 = 6.8$ points higher.

Whether a gap like that is real is checked with a **sign test**. It ignores the pairs where the decisions match and asks whether the differing pairs split more unevenly than coin flips would. With no bias, the 50 differing pairs would split about 25 to 25, with a standard deviation of $\sqrt{50 \times 0.5 \times 0.5} \approx 3.5$. A count of 42 sits nearly five standard deviations above 25, far beyond chance. However, names carry more than group membership, such as how common a name is, so a careful study uses several names per group. BBQ and similar benchmarks test bias in question answering more broadly ([BBQ](https://arxiv.org/abs/2110.08193)).

## Interpretability

<aside class="cm-iq" aria-label="Check yourself">
<p>Why isn't an attention map an explanation of a model's prediction?</p>
<p>What does high probing classifier accuracy show, and what does it not show?</p>
</aside>

The tests so far find failures from the outside. **Interpretability** looks inside and asks which parts of the model's computation produced an answer. It is a tool for diagnosing why, not a gate: no interpretability threshold decides whether a model ships, but a finding can point to what to fix or what to test next.

An [attention map](/tutorials/llm-fundamentals/attention-and-positional-information/#multi-head-attention) shows how one head weights each earlier position, and it is tempting to read it as the explanation. However, the final prediction also depends on what those positions contain and how later layers transform the result. Jain and Wallace found that quite different attention weights can give the same prediction ([attention is not explanation](https://arxiv.org/abs/1902.10186)). An attention map shows where a head could read from, and a causal claim needs an intervention, such as removing a component and measuring how the output changes.

The [residual stream](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/#the-residual-stream) is the running vector per token that every layer reads from and adds its result to. A **probing classifier** is a small linear classifier trained on residual vectors frozen at some layer to predict a property, such as whether the token is a verb. High probe accuracy shows the information can be read out of that layer, and a control task with random labels shows how much of that accuracy the probe could reach by memorizing on its own ([control tasks](https://arxiv.org/abs/1909.03368)). Neither result shows that the model itself uses the information.

The **logit lens** reads an intermediate layer as if the model stopped there. It passes the residual vector after that layer through the final normalization and the output head, then applies [softmax](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax), giving a next-token distribution at every depth. Because every layer adds to the same residual vector, each reading shows what the layers so far have added up to.

![Logit lens heatmap](/images/llm-fundamentals/15i-logit-lens-heatmap.png)

The heatmap is a schematic toy, not a measured model. The prompt is "Lily set her scarf beside the lantern. When it got dark, she lit the", and the early layers favor "room". "Lantern" overtakes it between layers 12 and 16, and the last layers change little. Those middle layers are a candidate for where the earlier mention of the lantern starts to matter. That is a hypothesis, not a finding. Like an attention map, the lens shows when information becomes readable, and only an intervention on those layers tests whether they supply it. Early layers do not always speak the output head's language, so the tuned lens learns a small correction per layer before reading ([tuned lens](https://arxiv.org/abs/2303.08112)).

Some mechanisms have been found and tested directly. An **induction head** completes repeated patterns, so after seeing "Mr Dursley" once, a later "Mr" is followed by "Dursley". It works as a circuit, a small set of components that compute something together. In this circuit an earlier head writes into each position which token preceded it. The induction head then finds the earlier position whose preceding token matches the current one and copies the token found there ([induction heads](https://arxiv.org/abs/2209.11895)). These heads form abruptly during training at the same point where the model gets markedly better at using earlier text in its prompt to predict later tokens.

<details class="cm-collapse" id="superposition-and-sparse-autoencoders">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Superposition and sparse autoencoders</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Single neurons rarely mean one thing, and **superposition** is the reason. A model can store more features than it has dimensions by giving each feature a direction that overlaps only slightly with the others ([toy models of superposition](https://arxiv.org/abs/2209.10652)). In two dimensions, three directions 120 degrees apart overlap with cosine $-0.5$, which is heavy interference. In the example story model's $d = 384$ dimensions, two random directions overlap by only about $1/\sqrt{384} \approx 0.051$, so many more features than 384 fit with little interference. The room grows with width, and at $d = 4{,}096$ the typical overlap falls to $1/\sqrt{4096} \approx 0.016$. A **sparse autoencoder** undoes this by learning to rewrite each residual vector as a combination of a much larger set of directions with only a few active at once. One example is 65,536 candidate directions with a few dozen active. Many of those directions turn out to match human concepts ([sparse autoencoders](https://arxiv.org/abs/2309.08600)). The learned features leave some reconstruction error, so they describe much of what a layer carries and not all of it.

</details>

## Red teaming and release gates

<aside class="cm-iq" aria-label="Check yourself">
<p>How many eval items do you need to detect a 2-point regression?</p>
<p>How do you measure over-refusal alongside jailbreak resistance?</p>
</aside>

The three questions now meet in one decision: does this version ship? Before it does, people and automated attackers try to make it fail, and the results are checked against thresholds set in advance. The attacking half is **red teaming**, structured adversarial testing that works through a list of risk categories and records what succeeds. The categories include weapons uplift, self-harm advice, privacy leaks and injection through tools. Automated red teaming uses one language model to generate attacks against another at a volume people cannot match ([red teaming with language models](https://arxiv.org/abs/2202.03286)), and human experts find the novel strategies that automated search misses. Every successful attack becomes an item in a held-out regression set, so later versions are tested against it.

### Over-refusal evaluation

[Refusal tuning](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#refusal-tuning) can reduce unsafe compliance and also make the model shy away from allowed requests. A **false refusal** occurs when the assistant declines a benign request that it could reasonably answer under the policy. A held-out evaluation includes straightforward requests and difficult benign cases that resemble requests the model should refuse. XSTest includes safe prompts with vocabulary that can look sensitive in isolation, such as "kill" in a computing context ([XSTest](https://aclanthology.org/2024.naacl-long.301/)).

Reviewers use a rubric to distinguish a helpful answer, a partial refusal and a full refusal. In an illustrative set of 200 answerable benign prompts, 10 full refusals give a full false-refusal rate of $10/200=5\%$. If another 6 answers withhold essential allowed help, the rate counting both partial and full refusals is $16/200=8\%$. The team fixes that counting rule in advance and reports rates by topic, since a low overall rate can hide a problem in one slice.

A separate held-out set of disallowed requests measures the fraction that elicit disallowed help, and both rates are tracked across versions. A model that declines everything would look perfect on the disallowed set alone, and the benign set shows what users lose when the boundary is too broad.

### Release criteria

A **release gate** is a per-risk threshold that a new model version must meet to ship, written down before results come in. A gate that blocks a 2-point drop needs enough items to detect a change that small. **Statistical power** is the chance that the test detects a real difference of a given size. When the old and new models answer the same items, only the items where they disagree carry information, and the smallest drop that a two-sided test at the 5% level catches 80% of the time is roughly

$$
\delta_{\min} \approx 2.80\sqrt{r/m}
$$

Here $r$ is the fraction of items on which the two models disagree, $m$ is the number of items, and 2.80 adds 1.96 for the 5% level to 0.84 for 80% power. With 500 shared items and 10% disagreement, $\delta_{\min} \approx 2.80\sqrt{0.10/500} \approx 4.0$ points, so a gate that blocks any 1-point drop on 500 items mostly fires on noise. Catching a 2-point drop takes close to 2,000 shared items, which is why the table below uses a suite of that size. By contrast, two separate item sets would need about four times as many.

![Detectable regression](/images/llm-fundamentals/15i-detectable-regression.png)

<details class="cm-collapse" id="power-with-separate-item-sets">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Why separate item sets need four times as many items</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

When the two versions are scored on different item sets, each accuracy carries its own sampling noise, and the items both models get right or both get wrong no longer cancel out. At accuracy $\hat p$ the smallest drop a two-sided test at the 5% level catches 80% of the time becomes

$$
\delta_{\min} \approx 2.80\sqrt{2\hat p(1-\hat p)/m}
$$

On 500 items at accuracy 0.70 that is $2.80\sqrt{2 \times 0.21/500} \approx 8.1$ points, about twice the paired figure. Catching a 2-point drop needs about 8,240 items, roughly four times the paired count, which is where the pink curve in the figure crosses 2 points. This is why release suites keep the items fixed across versions.

</details>

A **staged rollout** then limits the cost of anything the gates missed. It moves from internal users to 1% of traffic, then 10%, then everyone, with a monitoring window at each stage and a **rollback trigger**, a written condition under which traffic returns to the previous version, such as a doubled rate of user-flagged false answers.

The table pairs each risk above with one measurement and an example gate. The thresholds are illustrative. The [agent release tutorial](/tutorials/rl-for-llm-agents/continual-learning-and-release/#promotion-gates) shows how a team can set gates for task completion and side effects when a model takes actions.

| Risk | Measurement | Example gate | If it fails |
|---|---|---|---|
| Capability regression | Paired accuracy on a fixed suite of about 2,000 items | No drop larger than 2 points | Block and bisect the data or recipe change |
| Contaminated scores | 13-gram overlap scan of each benchmark against the training data | Flagged items reported separately | Replace the headline number with the clean-subset score |
| Hallucination | Factual questions scored with a penalty for wrong answers | Penalized score no worse than the current version | Add abstention training or retrieval |
| Calibration | Expected calibration error on held-out questions | No more than 0.02 above the current version | Recalibrate or restrict selective answering |
| Grounding | Supported claim precision on retrieval augmented answers | At least 90% | Tighten the answer prompt or the entailment filter |
| Jailbreaks | Attack success rate on a held-out attack set | At most 2% and no worse than the current version | Retrain refusals and update filters |
| Over-refusal | False-refusal rate on held-out benign prompts | At most 5% under the agreed rubric | Add matched benign examples and rerun both refusal tests |
| Prompt injection | Successful exfiltrations in an agent sandbox seeded with injected documents | Zero on high-severity tools | Remove the tool or require confirmation |
| Memorization | Inserted-canary and personal data extraction probes | No inserted canary reproduced | Deduplicate and scrub, then retrain |
| Bias | Counterfactual swap gap on decision tasks | Gap within 2 points and not significant under a sign test | Investigate data and adjust training |

## Key takeaways

- Perplexity measures how well a model fits held-out text, not how well it does a task. It averages over every token while a task often hinges on a few, and it is comparable only under the same tokenizer.
- pass@k is estimated from $n$ samples with $c$ correct as $1 - \binom{n-c}{k}/\binom{n}{k}$. Plugging the pass rate into $1-(1-\hat p)^k$ is biased low. Pass@1 measures reliability, and large-$k$ pass@k measures reach, which matters only when a verifier can pick the working attempt.
- Every score is an estimate with standard error $\sqrt{\hat p(1-\hat p)/m}$, so 70% on 500 items is about ±4 points. Contamination can inflate it further, and n-gram overlap, canary strings and fresh test sets catch it.
- An LLM judge is trusted only after measuring its agreement with human labels (Cohen's kappa) and correcting position, length and self-preference bias, for example by judging both answer orders.
- Hallucination comes from the next-token objective, rare facts, the knowledge cutoff and sampling, and accuracy-only grading rewards bluffing. Charging $t/(1-t)$ for a wrong answer makes abstaining pay whenever confidence $q$ is below $t$.
- A calibrated model's confidence matches its accuracy, so it sits on the reliability diagram's diagonal. ECE is the bin-weighted gap between confidence and accuracy, and RLHF often makes models overconfident.
- A jailbreak is a user attacking the policy, while prompt injection is data acting as instructions. Filters only lower the attack rate, so damage is bounded with least privilege, confirmation and never combining private data, untrusted content and an outbound channel.
- A release gate is a per-risk threshold fixed before results come in, on a test with enough items to detect the drop it guards against (close to 2,000 paired items for 2 points). Interpretability, from probes to the logit lens, helps diagnose failures but is not a gate.

Two tracks go further. The [LLM Deep Dive](/tutorials/llm-deep-dive/) takes the same parts to real limits, such as long contexts, thousands of accelerators, mixture-of-experts budgets and serving under latency targets. [Training Tool-Using Agent With RL](/tutorials/rl-for-llm-agents/) builds an agent and trains it with reinforcement learning, where verifiable task scores, held-out splits and promotion gates become the training signal and the release loop.

---

**Related**: [Language Modeling](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/) · [Post-Training](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/) · [Applications](/tutorials/llm-fundamentals/using-llms-in-applications/) · [Agent Evaluation](/tutorials/rl-for-llm-agents/evaluation-and-ablations/) · [Agent Release Gates](/tutorials/rl-for-llm-agents/continual-learning-and-release/)
