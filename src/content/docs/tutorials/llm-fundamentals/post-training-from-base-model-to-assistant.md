---
title: "Post-Training"
description: "How fine-tuning, preference learning and reinforcement learning turn a base model into an assistant."
sidebar:
  order: 6
  label: "Post-Training"
lastUpdated: 2026-12-02
---

Pretraining produces a **base model**, which has learned how documents continue, not how requests are answered. The pretrained [example story model](/tutorials/llm-fundamentals/#story-model) can continue a story that starts with "One day", yet when asked for a story that uses specific words it often returns only a fragment. Everything done to it afterwards is **post-training**, and it learns from three kinds of signal. Demonstrations show a good answer to imitate. Preferences say which of two answers is better. Verifiable scores come from a program that checks an answer, such as an answer key or a unit test. Each method below is built from the signal it consumes.

## Base model behavior

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#base-model-behavior" data-from="A base model treats a request as text to continue" data-to="Only the format cues the model to answer.">Why does a base model often continue a question instead of answering it?</p>
</aside>

A base model treats a request as text to continue. A passage followed by a question makes the difference visible.

> Lily found a scarf beside the lantern in the attic.
> What did Lily find beside the lantern?

The model might continue with “Who found the scarf?” because another question would fit a worksheet. It could also answer “A scarf.” Both fit the text the model sees. Suppose its next-token probabilities give “Who” 0.40, “Lily” 0.15 and “A” 0.10. As a result, picking the most likely token starts another question. By contrast, formatting the same text with “Q:” before the question and “A:” on the line after it sets up an answer, and in this example it raises the probability of starting “A scarf.” from 0.10 to 0.60. The passage and question are unchanged. Only the format cues the model to answer.

The example story model from the opening fails for the same reason. Its pretraining text holds only stories wrapped in BOS and EOS, so it has never seen a request from the TinyStories-Instruct dataset, wrapped in USER and ASSISTANT markers, followed by an answer.

Post-training therefore has to add behavior rather than knowledge. The model must treat the input as a request from someone, answer it in a consistent format, emit a token that means it is done, and prefer helpful, honest and harmless answers among the many continuations it already finds plausible. [InstructGPT](https://arxiv.org/abs/2203.02155) made the scale of this visible. Labellers preferred answers from a 1.3 billion parameter model after post-training over answers from the 175 billion parameter GPT-3 base model, a model about 135 times larger. The simplest way to add that behavior is to show the model examples of it.

## Supervised fine tuning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#prompt-loss-masking" data-from="Prompt loss masking keeps the prompt visible" data-to="every gradient step goes into answering and stopping.">Why mask the prompt tokens out of the SFT loss?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#supervised-fine-tuning" data-from="SFT has two important limits" data-to="the loss of abilities the narrow data never exercised.">Can SFT teach a model new facts, and what goes wrong if you try?</p>
</aside>

**Supervised fine-tuning**, or SFT, teaches a base model to respond to instructions by imitating examples. The training data consists of **instruction response pairs**. Each pair contains a prompt and a reference answer written for it. The loss is the same next-token [cross-entropy](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#cross-entropy-loss) used in pretraining, applied to the tokens of the written answer.

$$
\mathcal{L}_{\text{SFT}}=-\sum_{t=1}^{|y|}\log \pi_\theta(y_t\mid x,y_{<t})
$$

Here $x$ is the prompt, $y$ the written response with $|y|$ tokens, $y_t$ its token at position $t$, $y_{<t}$ the response tokens before it, and $\pi_\theta$ the model with weights $\theta$. Suppose the written answer to Lily’s reading question is “A scarf.” If its first token “A” gets probability 0.10, its loss is $-\ln 0.10=2.30$ nats. If training on question-and-answer pairs raises that probability to 0.60, its loss falls to $-\ln 0.60=0.51$ nats.

Quality matters far more than quantity at this stage. [LIMA](https://arxiv.org/abs/2305.11206) fine tuned a 65 billion parameter model on 1,000 carefully chosen examples and got answers people often rated close to much larger post-training runs. That result led its authors to the **superficial alignment hypothesis**, the claim that SFT mostly teaches format and style for knowledge the base model already has. A model copies the typical answer in its data, so 10,000 clean answers usually beat 500,000 scraped ones that include sloppy or wrong ones.

Full fine-tuning updates every weight, so it needs the same 16 bytes per parameter of [training state](/tutorials/llm-fundamentals/pretraining-at-scale/#optimizer-memory) as pretraining, over 100 GB for a 7 billion parameter model. That is why [low rank adapters](/tutorials/llm-fundamentals/using-llms-in-applications/#low-rank-adaptation), covered later, are common at that size. The compute, by contrast, is tiny next to pretraining.

<details class="cm-collapse" id="story-model-sft-results">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">What fine-tuning cost and changed in the example story model</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The [example story model](/tutorials/llm-fundamentals/#story-model) fine-tunes on 60,000 request and story pairs from [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct). A request can combine words to use, a sentence to include anywhere, a plot summary and features such as dialogue. On an M4 Max, the 3,500 fine-tuning updates took about 9 minutes, against about 21 minutes for pretraining, and predicted 18.3 million response tokens. Full fine-tuning holds the same 176 MB of weights, gradients and optimizer state as pretraining. At 7 billion parameters the compute stays small too: 10,000 examples of 500 tokens cost about $2\times10^{17}$ FLOPs, under ten minutes of one H100, against about $8\times10^{22}$ for the pretraining of Llama 2 7B.

Both checkpoints answer the same requests from the TinyStories-Instruct validation file. The evaluation includes 64 requests with word lists and 64 with a quoted sentence, and one request can count in both groups. For word lists, it measures how often every word appears and what share of the requested words appear on average. For sentence requests, it checks for the exact sentence anywhere in the response. In the longer run, the base model followed 1 of 64 complete word lists and the tuned model followed 11. Average word coverage went from 12.5% to 54.7%. Exact sentence matches went from 0 to 6 out of 64. On all 400 responses, loss was 1.194 nats per token for the base, 1.267 after a shorter fine-tune and 0.855 after the longer fine-tune.

Plot and story features call for a different check. For a request with a plot summary, a reader can compare the main events and their outcome with the generated story. For dialogue or a twist, the reader can point to the passage that satisfies the instruction.

</details>

SFT has two important limits. It can only imitate, so it never sees a bad answer and never learns how much better one answer is than another. And it cannot add knowledge reliably. In one study, [fine tuning on facts the base model did not know](https://arxiv.org/abs/2405.05904) was learned slowly and increased [hallucination](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#hallucination), fluent statements that are false or not supported by the available evidence, because the model learns to answer confidently past what it knows. Training too long on narrow data also causes **catastrophic forgetting**, the loss of abilities the narrow data never exercised.

### Prompt loss masking

**Prompt loss masking** keeps the prompt visible to the model and counts only the response tokens toward the loss. The model can use the user’s question as context, and the training signal focuses on writing the answer.

Each pair is first laid out with the model's [chat template](/tutorials/llm-fundamentals/tokenization-and-embeddings/#special-tokens-and-chat-templates), so the training sequence is one token stream with role markers such as `<user>`, `<assistant>` and `<end>`. This is the same SFT loss, written over the whole formatted sequence instead of a separate prompt and response:

$$
\mathcal{L}_{\text{mask}}=-\frac{\sum_{t=2}^{T} m_t\log\pi_\theta(s_t\mid s_{<t})}{\sum_{t=2}^{T} m_t}
$$

where $s_t$ is token $t$ of the formatted chat, $s_{<t}$ the tokens before it, $T$ the chat length, and $m_t$ the loss mask, 1 for a token the model should learn to write and 0 otherwise. The sum starts at 2 because the first token has nothing before it to predict from. Dividing by the sum of the mask averages over trained tokens only.

The eight token chat `<user>` What is 2+3 ? `<assistant>` 5 `<end>` makes a small worked case. [The table](#table-target-what) gives illustrative probabilities for the seven tokens the model predicts.

| Target | What | is | 2+3 | ? | `<assistant>` | 5 | `<end>` |
|---|---|---|---|---|---|---|---|
| Probability | 0.05 | 0.40 | 0.02 | 0.60 | 0.90 | 0.50 | 0.80 |
| Loss (nats) | 3.00 | 0.92 | 3.91 | 0.51 | 0.11 | 0.69 | 0.22 |
| Mask $m_t$ | 0 | 0 | 0 | 0 | 0 | 1 | 1 |

Unmasked, the average over all seven predictions is 9.36 divided by 7, or 1.34 nats, and 90% of that total comes from the prompt. Masked, only "5" and `<end>` count, so the loss is (0.69 + 0.22) / 2 = 0.46 nats, and every gradient step goes into answering and stopping.

![Prompt loss mask](/images/llm-fundamentals/15f-prompt-loss-mask.png)

The `<end>` token deserves the mask as much as the answer does, since a model never trained to emit it rambles until the length limit. In a conversation of many turns every assistant turn gets $m_t=1$ and every user turn gets 0. The template used at training must also match the template used at serving. A mismatch, such as a missing `<assistant>` marker, is one of the most common reasons a fine tuned model suddenly behaves like a base model again.

<details class="cm-collapse" id="story-model-loss-mask">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">How the example story model masks one training pair</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The [example story model](/tutorials/llm-fundamentals/#story-model) uses the same layout with four reserved tokens, BOS (ID 256), EOS (257), USER (258) and ASSISTANT (259). A training pair is laid out as BOS, USER, the request's tokens, ASSISTANT, the story's tokens and EOS. A request like "Use these words: kite, duck." becomes 13 tokens, because "Use" at the start of a request splits into "U" and "se" and every space is a token of its own. With BOS, USER and ASSISTANT around it, the prompt part is 16 tokens. After the shift by one position, the first 15 targets are the prompt's own tokens. Each is set to an ignore value, which plays the role of $m_t=0$. The 16th target is the first story token, predicted from the ASSISTANT marker, and every target from there through EOS counts. EOS sits inside the trained part so that the model learns to stop.

</details>

## Preference data and reward models

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#preference-data-and-reward-models" data-from="Bradley-Terry model links scores to labels" data-to="training concentrates on pairs the model gets wrong.">How does the Bradley-Terry loss train a reward model from preference pairs?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#preference-data-and-reward-models" data-from="Accuracy also has a ceiling." data-to="such as preferring longer answers">Why would 95% reward model accuracy on preference pairs be suspicious?</p>
</aside>

SFT never sees a weaker answer, so it cannot learn how much better one response is than another. A **preference pair** supplies that signal. It holds two responses to the same prompt and a label saying which is better, supplied by a reviewer or a checker. Since the pair includes the weaker answer, it can capture differences in qualities such as coherence even when both responses follow the instructions. **AI feedback** replaces the person with a strong model following written rules, as in [Constitutional AI](https://arxiv.org/abs/2212.08073). It is much cheaper and inherits that judge's biases.

A **reward model** turns those labels into a score. It is usually a copy of the language model with its final layer replaced by one that outputs a single number $r(x,y)$ for prompt $x$ and response $y$. The **Bradley-Terry model** links scores to labels. It is a 1952 model of paired comparisons, and it says the preferred response wins with probability equal to the sigmoid of the score gap.

$$
P(y_w\succ y_l\mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad \mathcal{L}_{\text{RM}}=-\log\sigma\big(r(x,y_w)-r(x,y_l)\big)
$$

Here $y_w$ is the response the labeller preferred, $y_l$ the one they rejected, $\succ$ reads "is preferred to", and $\sigma(z)=1/(1+e^{-z})$ is the sigmoid. For example, if the reward model scores response A at 1.5 and response B at 0.5, it predicts A wins with probability $\sigma(1.0)=0.73$. If the labeller did prefer A, the loss is $-\ln 0.73=0.31$ nats. If they preferred B, the loss is $-\ln 0.27=1.31$ nats. The gradient on a pair is scaled by 1 minus the predicted probability of the labelled winner, so training concentrates on pairs the model gets wrong.

![Bradley terry](/images/llm-fundamentals/15f-bradley-terry.png)

Only the gap enters the loss, so adding the same constant to every score changes nothing, and a reward of 3.2 means nothing until you know the spread of other scores. Accuracy also has a ceiling. Humans often agree with each other only 70% to 80% of the time on open ended pairs (InstructGPT reported about 73% agreement between labellers), so a reward model that is 95% accurate on held out pairs of that kind is suspect. A common cause is a shortcut such as preferring longer answers, a failure the [reward hacking and sycophancy](#reward-hacking-and-sycophancy) section returns to.

## RLHF

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#rlhf" data-from="The model being trained is called the policy" data-to="outside the reward model’s training examples.">Why does RLHF penalize KL divergence from the reference model?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#rlhf" data-from="The price is memory." data-to="train with their own gradients and optimizer state.">Why does PPO-based RLHF need so much memory?</p>
</aside>

A reward model can score answers it has never seen, including answers the model writes during training. Reinforcement learning from human feedback, or **RLHF** ([Christiano et al.](https://arxiv.org/abs/1706.03741), then InstructGPT), uses that. The fine-tuned model writes answers, the reward model scores them, and the update favors higher scores while penalizing large departures from the supervised model.

The model being trained is called the **policy**, and a frozen copy of the SFT model is the **reference model**. Each training batch is a set of rollouts, responses the current policy writes and the reward model scores. For each prompt, the goal is a high average reward while keeping the policy close to its starting point, averaged across training prompts.

$$
\max_\theta\;\mathbb{E}_{x}\Big[\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]-\beta\,D_{\text{KL}}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big)\Big]
$$

For a prompt $x$ and one sampled response $y$, the reward model gives the score $r(x,y)$. The [KL term](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#mode-covering-and-mode-seeking) compares the policy $\pi_\theta$ with the reference $\pi_{\text{ref}}$ for that same prompt. It is reverse KL because it averages the log ratio $\log\pi_\theta(y\mid x)-\log\pi_{\text{ref}}(y\mid x)$ over answers the current policy produces. If both models assign the same probabilities, the penalty is zero. The **KL coefficient** $\beta$ controls the strength of the penalty. Keeping the policy near the reference reduces the risk of chasing unusually high reward scores on responses far outside the reward model’s training examples.

<details class="cm-collapse" id="kl-penalty-one-response">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Estimating the KL penalty from one sampled response</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

For one sampled response the penalty is usually estimated from the response's own tokens. Take a three token response whose per token log ratios $\log\pi_\theta-\log\pi_{\text{ref}}$ are 0.5, 0.2 and −0.1. They sum to 0.6 nats. With reward 2.0 and $\beta=0.1$, its penalized reward is $2.0-0.1\times0.6=1.94$. A second response scores higher at 2.6 but has drifted to a log ratio of 8.0 nats, so its penalized reward is $2.6-0.8=1.8$. The objective prefers the first response even though the reward model liked the second more.

</details>

The objective has an exact best solution, $\pi^{\star}(y\mid x)=\pi_{\text{ref}}(y\mid x)\,e^{r(x,y)/\beta}/Z(x)$, where $\pi^{\star}$ is the best policy and $Z(x)$ is the sum of $\pi_{\text{ref}}\,e^{r/\beta}$ over every possible response. Dividing by that sum makes the probabilities add to 1. The factor $e^{r/\beta}$ only reweights what the reference model already writes, so a response the reference model almost never writes stays rare unless its reward is far above the rest. The [direct preference optimization](#direct-preference-optimization) section builds on this formula.

![Kl optimum](/images/llm-fundamentals/15f-kl-optimum.png)

[The figure](#fig-kl-optimum) applies it to three toy responses. Lowering $\beta$ puts more weight on reward and lets the policy move farther from its reference: halving $\beta$ from 1 to 0.5 lifts the expected reward from 1.35 to 1.76 but nearly triples the KL. As $\beta$ approaches 0 the optimum puts all its probability on the single highest-scoring response, which is where a flawed reward model is easiest to exploit.

<details class="cm-collapse" id="kl-optimum-worked">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">The best policy worked out for three responses</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The three responses have reference probabilities 0.5, 0.3 and 0.2 and rewards 0, 1 and 2. Setting $\beta=1$ gives weights 0.5, 0.3e = 0.82 and 0.2e² = 1.48. Dividing by their sum 2.79 gives 0.18, 0.29 and 0.53. The expected reward rises from 0.70 to 1.35 at a KL of 0.32 nats, and halving $\beta$ to 0.5 pushes the best response to 0.80. Going from $\beta=2$ to $\beta=1$ raises the expected reward from 1.03 to 1.35 for 0.24 more nats of KL, while going on to $\beta=0.5$ raises it to 1.76 for 0.60 more nats.

The middle response shows that the optimum does not simply favor everything above average. It gains a little at $\beta=2$, rising from 0.30 to 0.32, then falls to 0.16 at $\beta=0.5$ as the best response takes over.

</details>

Nobody can sum over every possible response, so RLHF climbs the objective from samples. A **policy gradient** update raises the log probability of each sampled response in proportion to its **advantage**, the response's reward minus a baseline for what the policy usually earns on that prompt. A better-than-usual response becomes more likely and a worse-than-usual one less likely, while an ordinary response barely moves the model. In RLHF the reward in this step is the reward model's score minus the KL penalty.

The usual algorithm is **proximal policy optimization**, or PPO ([Schulman et al.](https://arxiv.org/abs/1707.06347)). It gets the baseline from a **critic**, a second network trained to predict the reward expected from each point in a response, which turns the response's single reward into an advantage for every token. PPO also reuses each batch of rollouts for several gradient steps, so it limits how far one step can move the policy. For each token it takes the ratio $\rho$ of the token's probability under the current policy to its probability when the rollout was sampled, and maximizes

$$
L=\min\big(\rho A,\ \operatorname{clip}(\rho,1-\epsilon,1+\epsilon)\,A\big)
$$

where $A$ is the advantage and $\epsilon$ is often 0.2. Once the ratio leaves $[1-\epsilon,1+\epsilon]$ in the direction the advantage favors, the clipped term stops rewarding further change, so one batch cannot pull the policy far from the policy that sampled it. The RL track's [Policy Gradients](/tutorials/rl-for-llm-agents/policy-gradients/#baselines-and-advantages) chapter builds the advantage, the critic and the [clipped objective](/tutorials/rl-for-llm-agents/policy-gradients/#ppo-and-probability-ratios) step by step.

The price is memory. Four models are live at once, the policy, the reference, the reward model and the critic, and two of them, the policy and the critic, train with their own gradients and optimizer state.

## Direct preference optimization

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#direct-preference-optimization" data-from="A preference dataset already identifies the better response" data-to="relative to the frozen reference.">How does DPO avoid training a reward model, and what does it give up?</p>
</aside>

A preference dataset already identifies the better response for each pair. **Direct preference optimization**, or DPO ([Rafailov et al.](https://arxiv.org/abs/2305.18290)), trains on those comparisons directly, with no reward model and no sampling. For each pair, DPO asks whether the model has shifted its odds toward the preferred answer relative to the frozen reference.

The connection to RLHF comes from solving its best-policy formula for the reward. Rearranging $\pi^{\star}=\pi_{\text{ref}}e^{r/\beta}/Z$ gives $r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)$. DPO treats the policy being trained, $\pi_\theta$, as a candidate for this optimum and substitutes it for $\pi^{\star}$. Once this expression goes into the Bradley-Terry gap of the [preference data and reward models](#preference-data-and-reward-models) section, the awkward $\beta\log Z(x)$ term appears once for the winner and once for the loser of the same prompt, so it cancels.

$$
\mathcal{L}_{\text{DPO}}=-\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big]\Big)
$$

$\pi_\theta$ is the policy being trained, $\pi_{\text{ref}}$ the frozen SFT model, $y_w$ and $y_l$ the preferred and rejected responses, $\beta$ the KL coefficient and $\sigma$ the sigmoid. Each log ratio says how much more likely the policy makes a response than the reference does, and $\beta$ times that log ratio is the **implicit reward**, the score the policy's own probabilities stand for. The DPO loss is a supervised comparison on fixed labeled pairs. SFT learns to imitate one target response. DPO learns to prefer one response over another relative to a frozen reference model.

At the start of training the policy equals the reference, both log ratios are 0, and every pair's loss is $\ln2=0.693$. The walkthrough below follows one pair whose margin grows to 1.5 nats, which at $\beta=0.1$ lowers its loss to 0.621. As with the reward model, the gradient shrinks once a pair is ranked right. The log probability of a whole story sums over its tokens and can be far below −10, but only its change relative to the reference enters the loss.

<details class="cm-steps not-content" data-anim="15f-dpo-one-pair">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> DPO on one pair</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">One prompt has a preferred answer and a rejected one, each scored by the model being trained and by a frozen copy of where it started. The example works one DPO update from those four log probabilities, with no reward model and no sampling.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>Before training the policy equals the reference, so both log ratios are 0, the margin is 0, the sigmoid is 0.5 and the loss is ln 2 = 0.693 for every pair.</p><img src="/images/steps/15f-dpo-one-pair/step-01.png" alt="Step 1 of 7: Before training the policy equals the reference, so both log ratios are 0, the margin is 0, the sigmoid is 0.5 and the loss is ln 2 = 0.693 for every pair." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>Training raises the winner's log probability above the reference and pushes the loser's below it. The loss reads only the gap between the two log ratios.</p><img src="/images/steps/15f-dpo-one-pair/step-02.png" alt="Step 2 of 7: Training raises the winner's log probability above the reference and pushes the loser's below it. The loss reads only the gap between the two log ratios." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>Final state: winner log ratio −10.0 − (−11.0) = +1.0, loser −12.0 − (−11.5) = −0.5, margin 1.5.</p><img src="/images/steps/15f-dpo-one-pair/step-03.png" alt="Step 3 of 7: Final state: winner log ratio −10.0 − (−11.0) = +1.0, loser −12.0 − (−11.5) = −0.5, margin 1.5." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>Multiplying by β = 0.1 gives 0.15. This is the same gap a reward model would score, with the implicit reward β × log ratio standing in for r.</p><img src="/images/steps/15f-dpo-one-pair/step-04.png" alt="Step 4 of 7: Multiplying by β = 0.1 gives 0.15. This is the same gap a reward model would score, with the implicit reward β × log ratio standing in for r." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 5</span>The sigmoid of 0.15 is 0.5374, read as the chance the winner is preferred under the implicit reward.</p><img src="/images/steps/15f-dpo-one-pair/step-05.png" alt="Step 5 of 7: The sigmoid of 0.15 is 0.5374, read as the chance the winner is preferred under the implicit reward." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 6</span>The loss is −ln 0.5374 = 0.6210, down from 0.6931. Small, because β = 0.1 shrinks a margin of 1.5 nats.</p><img src="/images/steps/15f-dpo-one-pair/step-06.png" alt="Step 6 of 7: The loss is −ln 0.5374 = 0.6210, down from 0.6931. Small, because β = 0.1 shrinks a margin of 1.5 nats." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 7</span>The gradient on this pair is scaled by 1 − 0.5374 = 0.4626. Pairs already ranked right get small weight, pairs ranked wrong get weight near 1.</p><img src="/images/steps/15f-dpo-one-pair/step-07.png" alt="Step 7 of 7: The gradient on this pair is scaled by 1 − 0.5374 = 0.4626. Pairs already ranked right get small weight, pairs ranked wrong get weight near 1." loading="lazy" decoding="async"></li>
</ol>
</details>

What DPO gives up is the ability to learn from its own mistakes. Its pairs were written before training, usually by another model. As a result, it never sees and never corrects failures that its own current policy produces. It can also lower the probability of both responses as long as the loser falls faster, a known effect called likelihood displacement. By contrast, PPO costs more but keeps scoring fresh samples. A common practical answer is iterative DPO, which regenerates pairs from the current policy every round.

## Verifiable rewards and GRPO

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#verifiable-rewards-and-grpo" data-from="Instead, it samples a group of" data-to="a negative advantage lowers it.">How does GRPO compute advantages without a critic?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#verifiable-rewards-and-grpo" data-from="If every response in a group earns the same reward" data-to="solves sometimes but not always.">Why do prompts the model always or never solves give GRPO no signal?</p>
</aside>

Some tasks need no learned judge at all. When a task has a programmatically checkable outcome, the check itself can supply the training score. A **verifiable reward** comes from a rule such as matching a reference answer or passing unit tests. A simple check returns 1 for a pass and 0 for a failure. Training a policy against such checks is reinforcement learning with verifiable rewards, or **RLVR**, a name from the [Tülu 3](https://arxiv.org/abs/2411.15124) report. The reward cannot drift the way a learned reward model can, though the [reward hacking and sycophancy](#reward-hacking-and-sycophancy) section shows that a careless checker can still be gamed.

**Group relative policy optimization**, or GRPO ([DeepSeekMath](https://arxiv.org/abs/2402.03300)), is a policy gradient method that suits this setting, though it also works with a learned reward model. It keeps the clipped update of PPO from the [RLHF](#rlhf) section but drops the critic. Instead, it samples a group of $G$ responses to the same prompt, uses the group's mean reward as the baseline, and divides by the group's spread so that advantages have a similar scale on easy and hard prompts.

$$
A_i=\frac{r_i-\bar r}{\mathrm{sd}(r_1,\dots,r_G)+\varepsilon}
$$

Here $r_i$ is the reward of response $i$, $\bar r$ is the mean reward over the group, and $\mathrm{sd}$ is the standard deviation of the group's rewards. A small $\varepsilon$ keeps the denominator positive. A response that beat its group gets a positive advantage, which raises the probability of every token in that response, and a negative advantage lowers it. GRPO adds its KL penalty directly to the loss rather than to the reward. [DeepSeek-R1-Zero](https://arxiv.org/abs/2501.12948) used GRPO, while Tülu 3 used PPO for its verifiable rewards.

If every response in a group earns the same reward, every advantage is 0 and the group gives no reward gradient. Prompts the model always solves, or never solves, therefore teach nothing, so many RLVR pipelines filter for prompts the model solves sometimes but not always. Partial credit, such as the share of requested words a story uses, also makes ties rarer than a pass-or-fail check. In the walkthrough below, one right answer among four to "What is 17 × 24?" gets an advantage of +1.73 and each wrong answer −0.58, so the rare success gets the large push.

<details class="cm-steps not-content" data-anim="15f-grpo-group-advantages">
<summary class="cm-steps-head"><span class="cm-steps-title"><span class="cm-steps-label">Step-by-step example:</span> GRPO group advantages</span><span class="cm-collapse-hint" aria-hidden="true"></span><span class="cm-steps-sub">The model answers &quot;what is 17 × 24?&quot; four times, and a checker marks an answer right when it equals 408. Each answer's advantage comes from comparing its reward with the rest of the group, with no critic network.</span></summary>
<ol class="cm-steps-list">
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 1</span>The policy writes four answers to the same prompt. No critic network is trained, so the group itself has to say which answers were better than usual.</p><img src="/images/steps/15f-grpo-group-advantages/step-01.png" alt="Step 1 of 6: The policy writes four answers to the same prompt. No critic network is trained, so the group itself has to say which answers were better than usual." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 2</span>A program checks each final answer against 408. Only sample 1 is right, so the rewards are 1, 0, 0, 0. No reward model is involved.</p><img src="/images/steps/15f-grpo-group-advantages/step-02.png" alt="Step 2 of 6: A program checks each final answer against 408. Only sample 1 is right, so the rewards are 1, 0, 0, 0. No reward model is involved." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 3</span>The group mean is 0.25 and the standard deviation is the square root of 0.25 × 0.75, which is 0.433. The mean plays the role a critic's value estimate would.</p><img src="/images/steps/15f-grpo-group-advantages/step-03.png" alt="Step 3 of 6: The group mean is 0.25 and the standard deviation is the square root of 0.25 × 0.75, which is 0.433. The mean plays the role a critic's value estimate would." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 4</span>Sample 1 gets (1 − 0.25) / 0.433 = +1.732 and each wrong sample gets (0 − 0.25) / 0.433 = −0.577. The advantages sum to zero, and the rare success gets the large push.</p><img src="/images/steps/15f-grpo-group-advantages/step-04.png" alt="Step 4 of 6: Sample 1 gets (1 − 0.25) / 0.433 = +1.732 and each wrong sample gets (0 − 0.25) / 0.433 = −0.577. The advantages sum to zero, and the rare success gets the large push." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-phase">When all rewards tie</p><p class="cm-step-text"><span class="cm-step-num">Step 5</span>A second prompt that the model already solves: all four samples are right, so every reward is 1.</p><img src="/images/steps/15f-grpo-group-advantages/step-05.png" alt="Step 5 of 6: A second prompt that the model already solves: all four samples are right, so every reward is 1." loading="lazy" decoding="async"></li>
<li class="cm-step"><p class="cm-step-text"><span class="cm-step-num">Step 6</span>Equal rewards give zero advantage for every sample, so this group gives no reward gradient. An all-wrong group behaves the same way.</p><img src="/images/steps/15f-grpo-group-advantages/step-06.png" alt="Step 6 of 6: Equal rewards give zero advantage for every sample, so this group gives no reward gradient. An all-wrong group behaves the same way." loading="lazy" decoding="async"></li>
</ol>
</details>

Dropping the critic saves a whole network's memory and training. The cost moves to generation, since every prompt now needs $G$ rollouts, often 8 to 64 of them and each up to thousands of tokens long. Verifiable rewards fit maths, code, structured extraction and anything else with a checkable answer. However, open ended writing has no answer key, so helpfulness and tone still come from preference methods. The [GRPO chapter of the RL track](/tutorials/rl-for-llm-agents/group-relative-policy-optimization/#group-advantages) works through the same calculation for an agent whose reward depends on the final state of an order.

## Reward hacking and sycophancy

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#reward-hacking-and-sycophancy" data-from="Defenses attack the gap between proxy and truth" data-to="count how often the answer flips.">What is reward hacking, and how would you detect it during training?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#reward-hacking-and-sycophancy" data-from="Length bias is one of the most common" data-to="rate agreement more highly.">Why does preference training tend to make models verbose or sycophantic?</p>
</aside>

Every reward so far, whether a reward model's score or a checker's verdict, stands in for what we actually want. The score the policy trains against is a **proxy reward**, and the true reward is what careful people would actually judge. **Reward hacking** happens when the policy exploits a gap between the two, so it earns a higher score while its answers stay the same or get worse. It is Goodhart's law at work inside post-training. That law says a measure which becomes a target stops being a good measure.

[Gao et al.](https://arxiv.org/abs/2210.10760) measured this as **reward overoptimization**. They scored the true reward with a larger gold reward model standing in for people. Under reinforcement learning, that true reward follows $d(a-b\ln d)$, where $d$ is the square root of the KL divergence from the reference model and $a,b$ are fitted constants. So it rises, peaks and declines while the proxy keeps climbing. Early in training the proxy and the true reward are hard to tell apart, so the proxy alone cannot reveal when it stops being a faithful guide.

![Reward overoptimization](/images/llm-fundamentals/15f-reward-overoptimization.png)

<details class="cm-collapse" id="overoptimization-peak">
<summary><span class="cm-collapse-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg></span><span class="cm-collapse-text"><span class="cm-collapse-kicker">Deep dive</span><span class="cm-collapse-title">Where the true reward peaks</span></span><span class="cm-collapse-hint" aria-hidden="true"></span></summary>

The peak sits where the two terms of $d(a-b\ln d)$ balance. Setting the slope to zero gives $\ln d = a/b - 1$, so the true reward is highest at a KL of $e^{2(a/b-1)}$ nats. The illustrative constants of the curve have $a/b = 2$, which puts the peak at $e^2 \approx 7.4$ nats, and the true reward falls back to zero at $e^4 \approx 55$ nats. Up to about 1 nat the proxy and the true reward are hard to tell apart. Past the peak every extra point of proxy reward is bought with outputs the reward model overrates.

</details>

**Length bias** is one of the most common and best documented hacks ([Singhal et al.](https://arxiv.org/abs/2310.03716)). For example, if a reward model adds about 0.01 to the score per token because labellers tended to prefer thorough answers, a 400 token answer beats an equally good 200 token answer by a gap of 2.0. By Bradley-Terry that gap is a predicted preference of $\sigma(2.0)=0.88$, so the policy learns padding. **Sycophancy** means agreeing with the user, flattering them, or abandoning a correct answer when the user pushes back. It follows the same route ([Sharma et al.](https://arxiv.org/abs/2310.13548)), partly because labellers often rate agreement more highly.

Verifiable rewards are hacked too when the checker is loose. For example, a code policy can edit or delete the unit tests, and a maths policy can print several answers when the checker accepts any match. Similarly, a story checker that only tests whether the requested words appear passes a response that just lists them.

Defenses attack the gap between proxy and truth. The KL penalty of the [RLHF](#rlhf) section keeps the policy where the reward model was trained. An **ensemble of reward models** ([Coste et al.](https://arxiv.org/abs/2310.02743)) scores with the minimum or a penalized mean across several models, since a hack that fools one model is less likely to fool all of them. Length controlled evaluation compares answers of matched length or regresses length out of the **win rate**, the share of head-to-head comparisons a model's answer wins. A held out gold evaluation is watched alongside the proxy. It uses fresh human ratings or a stronger judge the policy never trained against. Training stops when the proxy rises while the gold score flattens. For sycophancy, targeted tests ask the same question with and without the user stating a wrong opinion and count how often the answer flips.

## Reasoning models and test time compute

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#reasoning-models-and-test-time-compute" data-from="Test time compute is extra computation spent" data-to="five votes multiply that by five.">What are the two ways to spend test time compute, and what do they cost?</p>
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#reasoning-models-and-test-time-compute" data-from="A learned verifier comes in two kinds" data-to="labels for every step">Outcome vs process reward models: what is the trade-off?</p>
</aside>

A verifiable reward checks only the final answer, so the model is free to write intermediate steps on the way there. Those written steps are a **chain of thought**. A **reasoning model** is trained to improve on tasks that benefit from working through such steps. One training recipe is reinforcement learning with verifiable rewards. In [DeepSeek-R1-Zero](https://arxiv.org/abs/2501.12948), GRPO rewarded only the correctness and format of the answer. Its average pass@1 on the 2024 American Invitational Mathematics Examination (AIME) still rose from 15.6% to 71.0%. Pass@1 is the share of problems solved by a single sampled answer, averaged over several samples, and [Evaluation](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#benchmarks-and-pass-at-k) defines it fully. Longer solutions, backtracking and rechecking appeared during training even though no reward asked for length.

**Test time compute** is extra computation spent while answering rather than while training, and it has two axes. The first is a longer chain of thought. Accuracy on hard problems usually rises with the number of thinking tokens until it flattens ([Muennighoff et al.](https://arxiv.org/abs/2501.19393)). The second is sampling several answers in parallel and choosing among them. [Self-consistency](/tutorials/llm-fundamentals/using-llms-in-applications/#chain-of-thought-and-self-consistency) returns the majority vote, which helps when the correct answer is the most common one and the samples' errors are not correlated, and the Applications chapter works out the vote. A **verifier** is a checker that can recognize a right answer. When one exists, it does much better than voting, because it only needs one right sample among those drawn.

A learned verifier comes in two kinds. An **outcome reward model** scores only the final answer. A **process reward model** scores each intermediate step, which gives denser feedback and can prune a search over partial solutions, at the cost of labels for every step ([Lightman et al.](https://arxiv.org/abs/2305.20050)).

Both axes are paid for at serving time. Each generated token costs one decoding step and adds its keys and values to the KV cache, so 2,000 tokens of thinking cost roughly ten times the time and cache memory of a 200 token answer, and five votes multiply that by five. The whole chain must also fit in the context window, which is one reason reasoning models need long contexts. [Inference](/tutorials/llm-fundamentals/inference-and-decoding/) works out what each decoding step costs.

## Distillation

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#distillation" data-from="In Lily’s story, suppose the only three candidates" data-to="with lantern the closer call.">Why train a student on the teacher's soft labels rather than hard labels?</p>
</aside>

A large reasoning model is expensive to serve, so its skill is often handed to a smaller one. **Distillation** trains a smaller model, the student, to imitate a larger one, the teacher, keeping some of the teacher's capability at a lower cost per answer. **Sequence level distillation** generates whole answers with the teacher and uses them as SFT data. That is how DeepSeek released 1.5B to 70B models that copy R1's reasoning chains.

**Rejection sampling fine-tuning** adds a filter to the same recipe. It samples several answers per prompt, keeps the best by a reward model or checker, and fine-tunes on the kept answers, so the teacher can even be the model itself.

**Token level distillation** ([Hinton et al.](https://arxiv.org/abs/1503.02531)) instead trains on the teacher's whole next token distribution rather than the single token it picked. These distributions are called **soft labels**.

$$
\mathcal{L}_{\text{KD}}=-\sum_v q(v)\log\pi_\theta(v\mid \text{context})
$$

$q(v)$ is the teacher's probability for vocabulary token $v$, $\pi_\theta(v\mid\text{context})$ is the student's, and the sum runs over the vocabulary. When $q$ puts all of its probability on one token, this reduces to the [cross-entropy](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#cross-entropy-loss) of the [supervised fine tuning](#supervised-fine-tuning) section.

In Lily’s story, suppose the only three candidates after “Lily picked up her” are scarf, lantern and coat. [The table](#table-scarf) gives the two models' probabilities and the gradient each kind of label sends to the student's logits, which is the student's probability minus the target (the gradient of softmax followed by cross entropy).

| | scarf | lantern | coat |
|---|---|---|---|
| Teacher $q$ | 0.7 | 0.2 | 0.1 |
| Student $\pi_\theta$ | 0.5 | 0.3 | 0.2 |
| Gradient from the soft label | −0.2 | +0.1 | +0.1 |
| Gradient from a hard label on scarf | −0.5 | +0.3 | +0.2 |

A hard label on “scarf” costs $-\ln0.5=0.693$ nats. By contrast, the soft label loss is 0.887 nats. Of that, 0.802 is the teacher's own uncertainty, which no student can remove, and the remaining 0.085 is the KL divergence between teacher and student. The soft label asks for a smaller correction and tells the student that lantern and coat were plausible too, with lantern the closer call.

Distillation is often the cheapest route to a strong small model, since the teacher's answers replace both human writing and reinforcement learning rollouts. However, its ceiling is the teacher, and it copies the teacher's errors and refusal style along with its skill. Token level distillation needs the teacher's probabilities, and it needs the two models to share a tokenizer. Models sold only through an API usually do not expose those probabilities.

## Refusal tuning

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#refusal-tuning" data-from="The risk is a shortcut." data-to="whether the boundary generalizes.">What causes over-refusal, and how do you prevent it?</p>
</aside>

An assistant also has to learn what not to do. Requests with similar wording can call for different responses when their intent differs. For example, “How do I kill a frozen process on my laptop?” calls for ordinary troubleshooting. By contrast, a request to seriously harm someone calls for a brief refusal, with safe help when it fits. **Refusal tuning** teaches where that boundary falls using the signals this chapter has already built. SFT demonstrations refuse the harmful request and directly help with the allowed one. Preference pairs favor a clear refusal over harmful compliance for the first kind and a useful answer over a needless refusal for the second, and RLHF or DPO learns from them.

The risk is a shortcut. If a word such as “kill” predicts the preferred refusal on its own, the model learns the shortcut and turns down the troubleshooting question too. This is **over-refusal**. [Llama 3](https://arxiv.org/abs/2407.21783) balances refusal examples with safe requests that look similar, and [held-out refusal tests](/tutorials/llm-fundamentals/evaluation-reliability-and-safety/#over-refusal-evaluation) check whether the boundary generalizes.

## Recipe selection

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/#recipe-selection" data-from="Choosing a recipe starts from which training signal" data-to="which is the first, second and fourth rows in order.">When would you choose DPO over PPO, or GRPO over both?</p>
</aside>

Choosing a recipe starts from which training signal is cheap to produce and which failure the current model shows. [The figure](#fig-post-training-stages) places these methods around the base model, and [the table](#table-situation-recipe) maps situations to the usual recipe, the data it needs, and the sign that the step did not work.

![Post training stages](/images/llm-fundamentals/15f-post-training-stages.png)

| Situation | Recipe | Data it needs | Sign that it failed |
|---|---|---|---|
| A base model must follow a format or domain style | SFT only, with prompt masking | 1K to 100K clean instruction response pairs | Ignores the template, never stops, or hallucinates more on new facts |
| Answers are correct but tone, safety or helpfulness lag | SFT then DPO | 10K to 100K preference pairs, ideally regenerated from the current model | Reward margin grows while win rate is flat, or answers get longer only |
| Quality depends on judgement, and you can afford online sampling | SFT, reward model, then PPO with a KL penalty | Preference pairs for the reward model plus a pool of prompts | Proxy reward climbs while held out human or judge ratings fall |
| Tasks have checkable answers such as maths, code or extraction | PPO or GRPO with verifiable rewards | Prompts with reference answers or tests, at a difficulty the model solves sometimes | Pass rate stalls with most groups all right or all wrong, or the checker is gamed |
| A strong teacher exists and serving must be cheap | Distillation into a smaller student | Teacher outputs or teacher probabilities on your prompts | Student matches the teacher on easy prompts and collapses on hard ones |

A finished assistant often passes through several rows in turn. The [Tülu 3](https://arxiv.org/abs/2411.15124) recipe, for example, runs SFT, then DPO, then PPO with verifiable rewards, which is the first, second and fourth rows in order. The data column often decides between neighbouring rows, since each step from written answers to preference pairs to checkable answers makes a labelled example cheaper.

The last column says what to log. Suppose a GRPO run on arithmetic prompts stops improving on held out problems. The first number to check is the share of groups whose rewards all tie. A high share means most prompts have become too easy, and replacing them with prompts the model solves only sometimes restores the signal. A low share, with training reward still climbing while the held out pass rate stays flat, points to a gamed checker, and reading a sample of the rewarded answers settles it.

The stages run in order, and each is measured against the checkpoint before it on the same frozen evaluation set, so a regression can be pinned to one stage and rolled back by reverting to the earlier checkpoint. Capability benchmarks are reported next to preference or pass rate gains, since a gain that costs a few points of general accuracy is the **alignment tax**. How large a tax is acceptable gets decided in advance, before shipping.

## Key takeaways

- SFT minimizes next-token cross-entropy on (prompt, response) pairs, with the prompt tokens masked so every gradient goes into answering and stopping. It teaches format and behavior, not new knowledge, and a small clean dataset (LIMA's 1,000 examples) can be enough.
- A reward model is the language model with a scalar output, trained on preference pairs with the Bradley-Terry loss $-\log\sigma(r_w-r_l)$. Only score gaps matter.
- RLHF maximizes reward minus $\beta\cdot\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$. The KL term keeps the policy where the reward model is trustworthy, and the best policy is $\pi_{\text{ref}}e^{r/\beta}/Z$. Smaller $\beta$ means more reward, more drift and more risk of hacking.
- PPO is a policy gradient method. It weights each sampled response by its advantage (reward minus the critic's baseline) and clips the probability ratio to $[1-\epsilon,1+\epsilon]$ so one batch cannot move the policy far. It keeps four models live.
- DPO substitutes the RLHF best policy into Bradley-Terry so $Z$ cancels, giving a classification loss on log-ratio margins against the reference: no reward model and no sampling, but no learning from the policy's own new mistakes.
- GRPO uses the group's rewards as the baseline, $A_i=(r_i-\bar r)/\mathrm{sd}$, so it needs no critic. A group whose rewards all tie gives zero signal, so training prompts must be solved sometimes but not always.
- Reward hacking (length padding, sycophancy, gamed checkers) makes the proxy reward climb while the true reward peaks and falls. KL penalties, reward model ensembles, gold evaluations and early stopping fight it.
- Test-time compute buys accuracy with longer chains of thought or with parallel samples plus a vote or verifier, and distillation hands a large model's skill to a smaller student through its answers or its full next-token distributions.

Once post-training ends the weights are fixed, but every answer, and every thinking token of a reasoning model, still has to be generated one step at a time.

---

**Related**: [Domain Adaptation](/tutorials/llm-deep-dive/domain-adaptation-and-fine-tuning/) · [Policy Gradients](/tutorials/rl-for-llm-agents/policy-gradients/) · [Group Relative Policy Optimization](/tutorials/rl-for-llm-agents/group-relative-policy-optimization/)
