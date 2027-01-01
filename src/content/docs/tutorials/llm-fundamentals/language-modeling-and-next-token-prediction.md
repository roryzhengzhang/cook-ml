---
title: "Language Modeling"
description: "How a language model predicts the next token, and how cross entropy, KL divergence, perplexity and bits per byte measure the prediction."
sidebar:
  order: 1
  label: "Language Modeling"
lastUpdated: 2026-12-03
---

A **language model** assigns probabilities to possible continuations one piece at a time, a process called **next-token prediction**. For example, after “the cat”, both “sat” and “jumped” are plausible, and whichever the model adds changes what makes sense next: after “jumped”, “down” becomes a natural next word. During generation the model uses those probabilities to choose what to append. When we score existing text, such as a story in the training set, we read the probability the model assigned to the piece that actually appeared.

The pieces are called **tokens**, and they can be whole words, parts of words, spaces, or punctuation. The set of tokens a model knows is its **vocabulary**. The [example story model](/tutorials/llm-fundamentals/#story-model) has 4,096 entries in its vocabulary, so each prediction gives a probability for every one of those entries.

![Next token chain](/images/llm-fundamentals/15a-next-token-chain.png)

[Each panel](#fig-next-token-chain) shows a few of the possible continuations at one position. To score “the cat sat”, we pick out the probability of “the” in the first panel, “cat” in the second, and “sat” in the third.

## Text as a token sequence

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/tokenization-and-embeddings/#text-units" data-from="A character tokenizer only needs about a hundred symbols" data-to="those tokens still preserve its spelling.">Why do LLMs predict tokens rather than words or characters?</p>
</aside>

A **tokenizer** turns text into a sequence of integer IDs the model can process. It splits the text into pieces and looks up each piece in the vocabulary. Smaller pieces let it represent words that have no ID of their own. The [Tokenization](/tutorials/llm-fundamentals/tokenization-and-embeddings/) chapter explains how those pieces are chosen.

Suppose a simple tokenizer represents “the cat sat” with the IDs `[12, 47, 83]`. The number 47 identifies “cat” wherever that token appears, while its place in this list tells us that “cat” is the second token in this sentence. The example story model’s real tokenizer also gives each of the two spaces a token of its own, as the [Tokenization](/tutorials/llm-fundamentals/tokenization-and-embeddings/) chapter shows. This chapter counts three tokens to keep the arithmetic short.

To predict “sat”, the model has the first two IDs, `[12, 47]`. Those earlier tokens make up the **prefix** for that prediction. We write a sequence of $T$ tokens as $x_1, \ldots, x_T$, so at position $t$ the model predicts $x_t$ from the prefix $x_{<t}$.

The prefix changes at every step. At the start, it is empty. When the model scores “cat”, it has already seen “the”, and when it scores “sat”, it has seen “the cat”. So each probability in the sentence is conditioned on a different prefix.

## The chain rule of probability

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#the-chain-rule-of-probability" data-from="A long sequence can contain hundreds of factors" data-to="replaces the product with a sum that we can store.">Why do we work with log probabilities instead of probabilities?</p>
</aside>

A language model predicts one token at a time, yet training and evaluation need the probability of a whole text. Each token’s chance depends on the tokens before it, so the probability of the whole text has to account for every choice that led there. The chain rule builds it from the next-token predictions.

In the [opening figure](#fig-next-token-chain), “the” gets a 20% chance at the start of the text. Only 10% of the probability from that branch goes to “cat”, so the chance of starting with both words is $0.2 \times 0.1 = 0.02$. From “the cat”, the chance of continuing with “sat” is 30%, which leaves $0.02 \times 0.3 = 0.006$, or a 0.6% chance of starting with “the cat sat”.

The 10% is a **conditional probability** because it assumes “the” has already appeared, and we write it as $P(\text{cat} \mid \text{the})$. The **chain rule** multiplies these probabilities in order, using everything that came before each token as its condition.

$$
P_\theta(x_1, \ldots, x_T) = \prod_{t=1}^{T} P_\theta(x_t \mid x_{<t}).
$$

The subscript $\theta$ denotes the model’s parameters, and $\prod$ multiplies one factor for every position from 1 through $T$. The first factor uses an empty prefix, so it measures how likely the token is at the start of the text.

Generation uses the same growing prefix. After the model chooses a token, it appends it and predicts again with that token in view. This is called **autoregressive** generation.

A long sequence can contain hundreds of factors, and their product can get surprisingly small. For example, if each observed token in a 1,000-token document gets probability 0.1, the product is $10^{-1000}$, which rounds to zero in 32-bit floating point. Taking the natural logarithm gives us the **log probability**, which replaces the product with a sum that we can store.

$$
\ln(0.2 \times 0.1 \times 0.3) = \ln 0.2 + \ln 0.1 + \ln 0.3 \approx -5.116.
$$

Exponentiating the sum recovers about 0.006. For scoring or training, we can work with the sum directly, and the loss in the [cross entropy loss](#cross-entropy-loss) section uses these same log probabilities with their signs flipped.

## N-gram models

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#smoothing" data-from="Smoothing removes the zeros, but it cannot fix a deeper limit" data-to="cats and dogs behave alike in stories.">What limitation of n-gram models do neural language models fix?</p>
</aside>

The chain rule needs a next-token probability for every prefix. The oldest way to get one is to count. An **n-gram** is a run of $n$ consecutive tokens, and an n-gram model estimates what comes next from how often these runs occur in the training text. That collection of text is called the **corpus**.

The longer the prefix, the harder it is to find examples that match it exactly. An n-gram model makes the **Markov assumption**, which here means estimating the probability from just the last $n-1$ tokens. For example, a trigram model can distinguish “the cat” from “a cat”, while a bigram model uses “cat” as its context in both cases. Longer contexts give the model more information, but they also make exact matches rarer.

Consider the small corpus “the cat sat . the dog sat . the cat ran .”, with each period counted as a token. “Cat” follows “the” in two of its three occurrences, so a bigram model gives $P(\text{cat} \mid \text{the}) = 2/3$. In general, $c(x_{t-1}, x_t)$ counts how often the pair occurs, and $c(x_{t-1})$ counts all the times that context was followed by a token.

$$
P(x_t \mid x_{t-1}) = \frac{c(x_{t-1}, x_t)}{c(x_{t-1})}.
$$

The same rule gives “sat” probability 1 after “dog”, because that was the only continuation the model saw. It gives “ran” zero, which is enough to make the chain-rule probability of “the dog ran” zero too. This is the **zero count problem**, which arises whenever a plausible sequence is missing from the training counts.

### Smoothing

Raw counts give a continuation zero probability if it never followed the current context in the training data. **Smoothing** gives these unseen continuations some probability.

**Add-one smoothing** gives one extra count to each of the six tokens in the vocabulary. After “dog”, that raises the total from 1 to 7. Each token’s new probability is its updated count divided by 7. “Sat” gets $2/7$ because it has one observed count and one added count. “Ran” gets $1/7$ from its added count alone.

![After “dog”, the raw counts give “sat” 100% probability and the other five tokens 0%. Adding one count per token raises the total count from 1 to 7. “Sat” gets 2/7 and each of “ran”, “the”, “cat”, “dog”, and the period gets 1/7.](/images/llm-fundamentals/15a-add-one-smoothing.png)

Adding a full count to every token can swamp the real counts when the vocabulary is large, so practical models add less (the project’s bigram baseline adds 0.1) or borrow probability from shorter contexts. Smoothing removes the zeros, but it cannot fix a deeper limit. Each context is a separate row of counts. For example, seeing “the cat ran” many times teaches the table nothing about “the dog ran”, even though cats and dogs behave alike in stories.

## Neural language models

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#neural-language-models" data-from="The output head compares that state with an output vector" data-to="a design called weight tying.">How does the output layer turn a hidden state into next-token scores?</p>
</aside>

A **neural language model** learns representations of tokens and the contexts they appear in. What the model learns about one token can help it make predictions from another that appears in similar contexts. That lets it make informed predictions about combinations it never saw during training. The Transformer models in later chapters can also read the whole prefix rather than only the last few tokens.

The model looks up each token’s **embedding**, a learned vector of numbers. For instance, the [example story model](/tutorials/llm-fundamentals/#story-model) gives each of its 4,096 tokens a 384-dimensional vector. The lookup ignores the context. For example, “cat” gets the same starting vector in “the cat” and “the black cat”, while the surrounding words can change how the model interprets it. The [Tokenization](/tutorials/llm-fundamentals/tokenization-and-embeddings/) chapter explains how these vectors are stored and learned.

The [Transformer blocks](/tutorials/llm-fundamentals/the-transformer-block-and-model-anatomy/) combine information from the prefix into a **hidden state** $h_t$ for the prediction position. The **output head** compares that state with an output vector $u_w$ for each possible token $w$. The comparison is a dot product, $h_t \cdot u_w$, which multiplies matching coordinates and adds them. The example story model reuses the embedding vectors as its output vectors, a design called [weight tying](/tutorials/llm-fundamentals/tokenization-and-embeddings/#weight-tying).

![Neural language model stages](/images/llm-fundamentals/15a-neural-language-model-stages.png)

For example, imagine a two-dimensional model whose hidden state is the embedding of the last token. Suppose “cat” has the vector $(1.0, 0.5)$, “dog” the vector $(0.9, 0.6)$, and “ran” the output vector $(2, 0)$. The score for “ran” after “cat” is $1.0 \times 2 = 2.0$, while after “dog” it is $0.9 \times 2 = 1.8$.

![Embedding scores](/images/llm-fundamentals/15a-embedding-scores.png)

If one training update moves the first coordinate of the “ran” vector from 2.0 to 2.1 and holds the other vectors fixed, the score rises by 0.10 after “cat” and by 0.09 after “dog”. Because “cat” and “dog” have similar vectors, a lesson learned from “the cat ran” also raises “ran” after “dog”. Training tends to give tokens that appear in similar contexts similar vectors, and that is the sharing a table of counts lacks.

To turn these scores into next-token probabilities, the model has to account for all the scores together.

## Logits and softmax

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#logits-and-softmax" data-from="Exponentiating very large logits can overflow" data-to="still gets a probability of about 0.731.">Why subtract the largest logit before the softmax?</p>
<p data-answer="/tutorials/llm-fundamentals/inference-and-decoding/#temperature-sampling" data-from="Sampling draws the next token at random" data-to="so the tail gains.">What does temperature do to the distribution?</p>
</aside>

The output head gives every vocabulary token a raw score called a **logit**. Logits rank the tokens, but they are not probabilities. They can be negative and need not add to 1, so they cannot say how much more likely one token is than another. For example, after “the cat”, the output head might score “sat” at 2.0, “ran” at 1.0, “is” at 0.5, and “the” at −1.0. “Sat” ranks highest, but the scores alone do not say by how much.

**Softmax** first gives each token a positive weight by exponentiating its logit, then divides each weight by the total. The weight for “sat” is $e^2 \approx 7.39$, which is about 0.609 of the total weight of 12.12.

$$
P_\theta(w \mid x_{<t}) = \frac{e^{z_w}}{\sum_{v} e^{z_v}}.
$$

The numerator is the weight for candidate $w$, and the denominator counts the weight of every candidate $v$, so the shares add up to 1. In this example, “ran” gets about 0.224, “is” gets 0.136, and “the” gets 0.030.

Exponentiating very large logits can overflow and make softmax numerically unstable. The usual fix is to subtract the largest logit from every logit before exponentiating. For example, with logits of 1,000 and 1,001, the shifted values are −1 and 0, so both exponentials are at most 1. The shift scales every weight by the same factor, which cancels when we divide by their sum. The larger logit still gets a probability of about 0.731.

The same shift lets the model compute a log probability directly. With $m$ as the largest logit, it never has to round a tiny probability to zero before taking its log.

$$
\ln P_\theta(w \mid x_{<t}) = (z_w-m) - \ln\sum_v e^{z_v-m}.
$$

The last term is the **log-sum-exp** of the shifted scores. It is the same normalization as dividing by the total weight, written as a subtraction in log space. The training loss uses this form.

During generation, many systems divide every logit by a number called the temperature before the softmax, which sharpens the distribution toward “sat” when it is below 1 and flattens it when it is above 1. Training always uses the plain softmax, and the [Inference](/tutorials/llm-fundamentals/inference-and-decoding/#temperature-sampling) chapter covers temperature as a decoding setting.

## Cross entropy loss

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#cross-entropy-loss" data-from="With a one-hot target, only the term for" data-to="and the same formula applies.">Are cross entropy and negative log likelihood the same loss?</p>
</aside>

A **loss function** turns the model’s predictions into a number that training tries to lower. For next-token prediction, **negative log likelihood**, or NLL, takes the negative log of the probability assigned to the observed token. The less probability the model gives that token, the larger the penalty.

The next-token loss averages those penalties over the $T$ tokens being scored.

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \ln P_\theta(x_t \mid x_{<t}).
$$

We already calculated the sum of the log probabilities for “the cat sat” in the [chain rule of probability](#the-chain-rule-of-probability) section. Flipping the sign gives a total loss of about 5.116 **nats**, the unit we get from using natural logs, and dividing by three gives 1.705 nats per token. “Cat” contributes the most to that total because it received the least probability.

After “the cat”, the model’s probabilities for all the possible next tokens make up its **predicted distribution**. The **target distribution** is the set of probabilities training asks the model to match. When the text says “the cat sat”, the target is one-hot: it gives “sat” probability 1 and every other token probability 0.

At position $t$, **cross entropy** multiplies the negative log of the model’s prediction for each token $w$ by that token’s target probability $y_{t,w}$. It sums those terms and averages the result over the $T$ positions.

$$
\mathcal{L}_{\text{CE}} = -\frac{1}{T}\sum_{t=1}^{T}\sum_w y_{t,w}\ln P_\theta(w \mid x_{<t}).
$$

With a one-hot target, only the term for “sat” survives, so cross entropy gives the same loss as NLL, and the two names are used interchangeably for next-token training. However, the target does not have to be one-hot. In [distillation](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#distillation), it is another model’s full next-token distribution, and the same formula applies.

## Perplexity

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#perplexity" data-from="To see why that is a number of choices" data-to="among 24 tokens and among 3.">What does a perplexity of 10 mean, and can you compare it across tokenizers?</p>
</aside>

A loss measured in nats per token is hard to picture. **Perplexity** converts the average loss $\mathcal{L}$ back into a number of choices.

$$
\text{PP} = e^{\mathcal{L}}.
$$

To see why that is a number of choices, take a model that guesses uniformly among six tokens. Each gets probability $1/6$, so the loss is $\ln 6$ nats per token, and exponentiating it gives back 6. In general, a perplexity of $k$ means the model was, on average, as uncertain as a fair choice among $k$ tokens at each position. For “the cat sat”, $e^{1.705} \approx 5.50$, or about five and a half choices per token. On the same text, lower is better.

The same argument gives a natural starting point. A model that spreads probability evenly over the whole vocabulary has a perplexity equal to the vocabulary size, 4,096 for the example story model, and an untrained model starts close to that, because its random initial logits are nearly equal and softmax turns them into a nearly uniform distribution. On held-out TinyStories text, the bigram baseline reaches a perplexity of 23.8 and the trained story model reaches 2.86. That is roughly the difference between a fair pick among 24 tokens and among 3.

<details class="cm-steps not-content" data-anim="15a-perplexity-walkthrough">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> Perplexity</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">How next-token probabilities turn into an average loss and then a perplexity.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>At the start of text the model gave &quot;the&quot; probability 0.2. The loss is minus the natural log, -ln 0.2 = 1.609 nats.</p><img src="/images/steps/15a-perplexity-walkthrough/step-02.png" alt="Step 1 of 5: At the start of text the model gave &quot;the&quot; probability 0.2. The loss is minus the natural log, -ln 0.2 = 1.609 nats." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>After &quot;the&quot; it gave &quot;cat&quot; only 0.1, so this position costs 2.303 nats, the largest surprise in the sentence.</p><img src="/images/steps/15a-perplexity-walkthrough/step-03.png" alt="Step 2 of 5: After &quot;the&quot; it gave &quot;cat&quot; only 0.1, so this position costs 2.303 nats, the largest surprise in the sentence." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>After &quot;the cat&quot; it gave &quot;sat&quot; 0.3, costing 1.204 nats. The total is 5.116 nats and the sentence probability is 0.2 × 0.1 × 0.3 = 0.006.</p><img src="/images/steps/15a-perplexity-walkthrough/step-04.png" alt="Step 3 of 5: After &quot;the cat&quot; it gave &quot;sat&quot; 0.3, costing 1.204 nats. The total is 5.116 nats and the sentence probability is 0.2 × 0.1 × 0.3 = 0.006." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>The loss averages 1.705 nats over the 3 tokens, and exponentiating that average gives the perplexity. Perplexity 5.50 means the model was as uncertain as a fair choice among about 5.5 tokens at each step.</p><img src="/images/steps/15a-perplexity-walkthrough/step-05.png" alt="Step 4 of 5: The loss averages 1.705 nats over the 3 tokens, and exponentiating that average gives the perplexity. Perplexity 5.50 means the model was as uncertain as a fair choice among about 5.5 tokens at each step." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>A model that spreads probability evenly over the example story model's 4,096 tokens pays ln 4,096 = 8.32 nats on every token, so its perplexity is the vocabulary size. The untrained example story model scored 8.08 nats, a perplexity of 3,219, close to this number.</p><img src="/images/steps/15a-perplexity-walkthrough/step-06.png" alt="Step 5 of 5: A model that spreads probability evenly over the example story model's 4,096 tokens pays ln 4,096 = 8.32 nats on every token, so its perplexity is the vocabulary size. The untrained example story model scored 8.08 nats, a perplexity of 3,219, close to this number." loading="lazy" decoding="async"></li>
</ol>
<div class="cm-steps-notes">
<p>The running score rises from 5.0 after “the” to 7.07 after the unexpected “cat”, then settles at 5.50 after “sat”. It swings sharply because we are averaging only three predictions. A larger set of text held out from training gives a better read on how the model predicts new text.</p>
</div>
</details>

Those two models can be compared because they use the same tokenizer, so they score the same sequence of tokens. Perplexity is an average per token, and a different tokenizer changes what a token is. For example, a tokenizer that splits the same text into more pieces, some of them easy to predict like the last piece of a word, can lower the per-token average without predicting the text any better. To compare models with different tokenizers, we convert the total loss to bits (dividing by $\ln 2$) and divide it by the length of the text in bytes instead, a measure called **bits per byte**. [Evaluation and Safety](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#intrinsic-and-task-evaluation) explains how to check task quality separately from fit to text.

<details class="cm-collapse" id="bits-per-byte-across-tokenizers">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Bits per byte across tokenizers</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

Bits per byte, or BPB, divides the total loss in bits by the UTF-8 byte count $B$ of the original text, which is the same for every tokenizer. Base-2 logs express prediction loss in bits. For example, if the model gives “sat” probability 0.5, the token adds $-\log_2 0.5 = 1$ bit to the ideal compressed length.

$$
\text{BPB} = \frac{\sum_{t=1}^{T}-\log_2 P_\theta(x_t\mid x_{<t})}{B} = \frac{T\mathcal{L}}{B\ln 2}.
$$

Here $T\mathcal{L}$ is the total loss in nats over the tokens that encode the text. Dividing by $\ln 2$ converts the total to bits.

In [the figure](#fig-bits-per-byte), Model A spends 12.0 nats on six tokens and Model B spends 12.6 on nine. Model B’s extra tokens bring its perplexity down to 4.06 versus 7.39 for Model A. Both models are scoring the same 22 bytes, so Model A’s lower total gives it the better bits-per-byte score, 0.787 versus 0.826.

![Bits per byte](/images/llm-fundamentals/15a-bits-per-byte.png)

</details>

## Maximum likelihood and KL divergence

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#data-entropy-and-kl-divergence" data-from="The entropy depends only on the data, so training cannot change it" data-to="still teach the model the 50–50 odds.">Why does minimizing cross entropy minimize KL divergence to the data?</p>
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#mode-covering-and-mode-seeking" data-from="Maximum likelihood minimizes forward KL" data-to="This is mode seeking.">Forward or reverse KL: which covers modes and which seeks them?</p>
</aside>

Perplexity tells us how well a model fits text. The next question is what training on this loss actually makes the model learn. Suppose the training text says “the cat sat”. A model that gives “sat” a 60% chance after “the cat” does better on it than one that gives it 30%. **Maximum likelihood** training extends that comparison to the whole training corpus and picks the parameters that give it the highest probability.

By the chain rule, the log of that probability is a sum of per-token log probabilities. The average loss is that sum with its sign flipped, divided by the number of tokens. Any change that raises the probability of the training text therefore lowers the loss, so minimizing cross entropy with one-hot targets is maximum likelihood.

### Data entropy and KL divergence

One training example only says which token came next, but across a corpus the same prefix has several continuations. Imagine ten examples of “the cat”. Five continue with “sat” and five with “ran”. These next-token odds make up the **data distribution** $P_{\text{data}}$.

A model that predicts 50–50 gets the same loss on either token, $-\ln 0.5 \approx 0.693$ nats. By contrast, a model that gives “sat” a 90% chance gets a small loss of 0.105 when “sat” appears. It gives “ran” only a 10% chance and gets a loss of 2.303 when “ran” appears. Since both tokens appear equally often, each loss gets half the weight.

$$
0.5(-\ln 0.9) + 0.5(-\ln 0.1) \approx 1.204\text{ nats}.
$$

No model can do better than 0.693 nats here, because the next token really is a coin flip. That floor is the **entropy** of the data. The 90–10 model pays an extra 0.511 nats because its odds are wrong, and that extra loss is the **Kullback-Leibler divergence**, or KL divergence, from the data to the model.

In general, the model’s average loss against the data is the cross entropy $H(P_{\text{data}}, P_\theta)$, and the floor is the entropy $H(P_{\text{data}})$. Both average a negative log probability over tokens drawn from the data. The cross entropy uses the model’s probability, and the entropy uses the data’s own.

$$
H(P_{\text{data}}, P_\theta) = -\sum_w P_{\text{data}}(w) \ln P_\theta(w), \qquad H(P_{\text{data}}) = -\sum_w P_{\text{data}}(w) \ln P_{\text{data}}(w).
$$

Their difference is the KL divergence. It adds up the extra loss for each possible next token $w$, weighted by how often the data produces it, and subtracting the two sums above gives exactly this.

$$
D_{\text{KL}}(P_{\text{data}} \,\Vert\, P_\theta) = \sum_w P_{\text{data}}(w) \ln \frac{P_{\text{data}}(w)}{P_\theta(w)}, \qquad H(P_{\text{data}}, P_\theta) = H(P_{\text{data}}) + D_{\text{KL}}(P_{\text{data}} \,\Vert\, P_\theta).
$$

The entropy depends only on the data, so training cannot change it. Minimizing cross entropy is therefore the same as minimizing the KL divergence from the data to the model, and the loss reaches its floor only when the model’s odds match the data’s. That is how one-hot targets, one observed token at a time, still teach the model the 50–50 odds.

### Mode covering and mode seeking

KL divergence is not symmetric, and the direction matters when the model cannot match the data exactly. [The figure](#fig-mode-covering) draws the same idea for a continuous variable instead of tokens. In it, the data has two equally common peaks, or **modes**, one near −2 and one near +2, and the model can fit only one bell curve.

Maximum likelihood minimizes **forward KL**, $D_{\text{KL}}(P_{\text{data}} \Vert P_\theta)$, which averages over examples from the data. Any example the model gives almost no probability costs a large loss, so the best single curve is wide enough to reach both groups, even though it also puts probability on the empty gap between them. This is mode covering. **Reverse KL**, $D_{\text{KL}}(P_\theta \Vert P_{\text{data}})$, averages over the model’s own outputs instead. It penalizes the model for producing values the data rarely contains, so the best curve sits narrowly on one group and ignores the other. This is mode seeking.

![Mode covering](/images/llm-fundamentals/15a-mode-covering.png)

Forward KL suits pretraining, which rewards the model for predicting every example it sees. Reverse KL suits settings where the model must generate plausible outputs and may cover only some of the patterns in the data. If the model could match the data exactly, KL would be zero in both directions.

## Teacher forcing and exposure bias

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#exposure-bias" data-from="Exposure bias is the gap between learning from prefixes" data-to="never return to the cat.">What is exposure bias?</p>
</aside>

Maximum likelihood says what to minimize. Teacher forcing is how a training step computes that loss for a whole sequence.

Suppose the training text says “the cat sat”. After “the”, the model’s top guess is “dog”, and it gives “cat” only a 10% chance. The loss for that prediction is $-\ln 0.10 \approx 2.30$ nats. For the next prediction, the model still sees “the cat” from the training text, not its own guess, and tries to predict “sat”. Giving the model the actual earlier tokens at each position is called **teacher forcing**.

The input tokens are `["the", "cat"]` and the targets are `["cat", "sat"]`. The target list starts one token later because each position predicts the token that follows it. In code, the input drops the last token of the sentence and the targets drop the first.

Teacher forcing is useful when we have example text to learn from. In pretraining that text comes from the corpus. In [supervised fine-tuning](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#supervised-fine-tuning), it can be a reference answer. Because all the input tokens are known up front, the model can score every position in one pass. The Attention chapter’s [causal mask](/tutorials/llm-fundamentals/attention-and-positional-information/#the-causal-mask) makes this possible by letting each position read its prefix while hiding the tokens that come later.

![Teacher forcing and generation](/images/llm-fundamentals/15a-teacher-forcing-and-generation.png)

### Exposure bias

Teacher forcing always gives the model the true prefix, but generation gives it the model’s own earlier choices. In autoregressive generation, the model samples a token, appends it to the prefix and repeats. In [the figure](#fig-teacher-forcing-and-generation), the model starts with “the” and samples “dog”, so its next prediction uses “the dog” as the prefix. In this run, that first choice leads to “the dog ran to the park”.

**Exposure bias** is the gap between learning from prefixes in the training text and generating from prefixes the model wrote itself. During generation, an early mistake can become part of the context for everything that follows. For example, the training text in [the figure](#fig-teacher-forcing-and-generation) is about a cat, but the model samples “dog” after “the”. Every later token is chosen to fit “the dog”, so the model can write a sensible “the dog ran to the park” and still never return to the cat.

Teacher-forced loss therefore measures prediction from correct prefixes only. To see whether a model recovers from its own mistakes, we have to let it write the whole text. Some [reinforcement learning methods](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#rlhf) train in exactly this setup. The model writes an answer, and a score on the finished answer guides the update.

## Key takeaways

- The chain rule writes the probability of text as a product of next-token probabilities, $\prod_t P_\theta(x_t \mid x_{<t})$. We add log probabilities instead of multiplying, because the product underflows to zero.
- N-gram models estimate next-token probabilities from counts over the last $n-1$ tokens. They give unseen pairs zero probability, which smoothing patches, and they cannot share what they learn between similar words. Neural models share through learned vectors.
- A neural model scores every vocabulary token with a logit, the dot product of the hidden state and that token’s output vector. Softmax exponentiates and normalizes the logits, and subtracting the largest logit first (the log-sum-exp form) keeps it from overflowing.
- The training loss is cross entropy: the average negative log probability of each observed token, in nats. With a one-hot target it equals the NLL.
- Perplexity is $e^{\text{loss}}$, the effective number of equally likely choices per token. Uniform guessing gives the vocabulary size. Compare perplexity only between models with the same tokenizer, and use bits per byte otherwise.
- Minimizing cross entropy is maximum likelihood. Cross entropy equals the data’s entropy plus the KL divergence from the data to the model, and the entropy is fixed, so training minimizes forward KL. Forward KL is mode covering and reverse KL is mode seeking.
- Teacher forcing feeds the true prefix at every position, so one pass scores a whole sequence. Exposure bias is the mismatch at generation time, when the model’s own mistakes become its prefix.

Every quantity here, from the size of the softmax to the perplexity, is counted in tokens, so the tokenizer decides what those numbers mean.

---

**Related**: [Tokenization](/tutorials/llm-fundamentals/tokenization-and-embeddings/) · [Inference](/tutorials/llm-fundamentals/inference-and-decoding/) · [Evaluation and Safety](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/)
