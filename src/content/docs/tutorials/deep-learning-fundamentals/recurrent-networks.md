---
title: "Recurrent Networks"
description: "Networks for sequences: embeddings, recurrence, backpropagation through time, LSTM and GRU, sequence-to-sequence models and where recurrence still fits."
sidebar:
  order: 10
  label: "Recurrent Networks"
lastUpdated: 2026-12-31
---

Text, speech and sensor readings don't come in a fixed size. One sentence has four words and the next has forty. The order matters as well, since "dog bites man" and "man bites dog" use the same words. A network with a fixed number of inputs has no natural way to deal with either.

Recurrent networks read a sequence one step at a time and carry a summary of what they've seen so far. For about two decades they were the standard tool for language and speech. Transformers have since replaced them in most of those uses, but the problems recurrent networks ran into explain why transformers look the way they do. The idea of a running state has also come back in newer models for long sequences.

## Embeddings

Networks work on numbers, so each word has to become a vector before anything else can happen. A vector with a 1 in the word's position and zeros elsewhere would do, but it makes every pair of words equally different. Whatever the network learns about "cat" says nothing about "kitten".

An **embedding** gives each word a short vector of learned numbers, typically a few hundred. It's just a table with one row per word, and looking up a row is the same as multiplying the table by that long vector of zeros and a 1. The rows are trained like any other weights.

Words that appear in similar contexts end up with similar vectors, because that helps with almost any prediction task. [Word2vec](https://arxiv.org/abs/1301.3781) made this popular in 2013 by training embeddings on their own, with the simple task of predicting nearby words. Directions in the space sometimes carry meaning. The step from "man" to "woman" is close to the one from "king" to "queen".

Each word gets one vector there, so the "bank" of a river and the one that holds your money are the same point. Models that read the whole sentence fix that by computing a new vector for each use. Embeddings also work for anything else you can list, such as products, users or cities. [Tokenization and Embeddings](/tutorials/llm-fundamentals/tokenization-and-embeddings/) goes into how modern models split text before the lookup.

## Recurrence

To read a sequence of any length with a fixed set of weights, we can apply the same small network at every step and let it pass a note to itself. The note is the **hidden state** $h_t$:

$$
h_t = \tanh(U x_t + W h_{t-1} + b)
$$

$x_t$ is the input at step $t$, and $h_{t-1}$ is the state left over from the step before. If a prediction is needed at every step, it's computed from $h_t$ with another matrix $V$.

![A recurrent network over four words](/images/deep-learning-fundamentals/20j-unrolled-rnn.png)

Drawn out like this, a recurrent network is a deep network with one layer per word, in which all layers share the same weights. It's the [weight sharing](/tutorials/deep-learning-fundamentals/convolutional-networks/#two-assumptions) of convolutions, applied to time. It assumes that the rule for reading a word doesn't depend on where in the sentence the word stands.

How you use the outputs depends on the task. Sentiment analysis reads the whole text and predicts once at the end. Tagging each word needs an output at every step. Predicting the next word, as in the figure, also uses every step, and the targets are simply the input moved by one.

If the whole sequence is available, a second network can read it backward, and joining the two states gives each word context from both sides. That's a **bidirectional** network. It can't be used to predict the next word, since it would already have seen it.

## Backpropagation through time

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/recurrent-networks/#backpropagation-through-time" data-from="multiplied by the same matrix once per step" data-to="grows by a factor of 117.">What happens to a gradient that is scaled by 0.9 or 1.1 at each of 50 steps?</p>
</aside>

Training works on the unrolled picture with ordinary backpropagation. The only special thing is that each weight is used at every step, so its gradient is the sum of the contributions from all of them. People call this **backpropagation through time**.

It brings back the [vanishing gradient](/tutorials/machine-learning-basics/neural-networks/#stable-training) in its worst form. In a feed-forward network, the matrices along the path differ and can partly make up for each other. Here the gradient is multiplied by the same matrix once per step, along with the slope of tanh, which is at most 1. If each step scales it by 0.9, then after 50 steps about half a percent is left. If each step scales it by 1.1, it grows by a factor of 117.

Exploding gradients are the easier half, since [clipping](/tutorials/deep-learning-fundamentals/optimization/#gradient-clipping) deals with them. Vanishing ones do their damage silently. The network trains, the loss goes down, and it simply never learns connections between distant words. In "The keys that I left on the kitchen table are", the verb depends on "keys", eight words earlier.

For long sequences there's also the matter of memory. **Truncated** backpropagation runs the state forward through the whole sequence and only sends gradients back a fixed number of steps, say 100. Anything that depends on a longer connection can't be learned directly.

## LSTM

The plain network overwrites its whole state at every step. To remember something for long, it has to copy it correctly each time, through a matrix and a tanh that both distort it.

The **long short-term memory** network, or LSTM, adds a second state $c_t$ that's changed by addition. Three **gates** control it. Each gate is a small layer with a sigmoid that outputs numbers between 0 and 1, based on the current input and the previous hidden state.

$$
\begin{aligned}
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

The forget gate $f_t$ decides how much of the old memory to keep, the input gate $i_t$ decides how much of the new candidate $\tilde{c}_t$ to write, and the output gate $o_t$ decides how much to show. As before, $\odot$ multiplies entry by entry. When $f_t$ is close to 1 and $i_t$ close to 0, the memory passes through unchanged, and so does its gradient. If that sounds like a [residual connection](/tutorials/deep-learning-fundamentals/initialization-and-normalization/#residual-connections), it should. The LSTM had the idea in [1997](https://doi.org/10.1162/neco.1997.9.8.1735).

A practical detail is to start the forget gate's intercept at 1, so that the network remembers by default.

The **gated recurrent unit**, or [GRU](https://arxiv.org/abs/1406.1078), simplifies this to two gates and a single state. It has about a quarter fewer parameters and usually performs about as well.

## Memory by distance

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/deep-learning-fundamentals/recurrent-networks/#memory-by-distance" data-from="neither of them got past guessing" data-to="one plain network did.">Did the LSTM reliably solve the recall task at 40 steps?</p>
</aside>

It's easy to say that gates fix the memory problem. We tested how far that goes. On the left, we measured how much of the gradient from the last step reaches earlier inputs in untrained networks. On the right, networks had to name the first symbol of a sequence after reading a stretch of noise. Each was trained for 1,200 steps, with four random starts.

![Memory in three recurrent networks](/images/deep-learning-fundamentals/20j-memory-by-distance.png)

Thirty steps back, the plain network's gradient has shrunk to about 5 billionths of its size. The LSTM still has 0.26%. Part of this comes from starting its forget gate open, which we did for the LSTM only.

The LSTM and the GRU recalled the symbol perfectly at 20 steps. The plain network was unreliable from 10 steps on, where some starts succeeded and others failed. At 40 steps the picture turns messier. The LSTM and GRU failed in the time we gave them, and neither of them got past guessing by any useful margin, while one plain network did. With more training the gated networks would likely learn it. The lesson is that gates slow down the forgetting. They don't remove it, and learning what to remember over long distances stays hard.

## Sequence to sequence

Translation takes one sequence and produces another of a different length, in a different order. A network that outputs one word per input word can't do that.

The [sequence-to-sequence](https://arxiv.org/abs/1409.3215) design uses two networks. The **encoder** reads the source sentence and ends with a final state. The **decoder** starts from that state and writes the translation one word at a time, feeding each word it produces back in as the next input, until it outputs a special end symbol.

During training, the decoder is given the correct previous word, which is known as [teacher forcing](/tutorials/llm-fundamentals/language-modeling-and-next-token-prediction/#teacher-forcing-and-exposure-bias). At prediction time it only has its own earlier output, and one bad word can lead it astray. Rather than always taking the single most likely word, **beam search** keeps several partial translations alive and returns the best finished one.

The design has an obvious weak point. Everything about the source sentence has to fit into one vector, whether it has five words or fifty. Quality dropped on long sentences, and the repair for that led to attention.

## Recurrence today

Recurrent networks have a second limit that no gate can fix. Step 100 can't start until step 99 is done, so a GPU that could do thousands of operations at once spends most of its time waiting. For training on huge collections of text, that alone was enough to lose to transformers.

Their strength is the flip side. Memory use doesn't grow with the length of the sequence, and each new step costs the same. That makes them a good fit for small devices, streaming audio and long sensor logs. Newer [state space models](/tutorials/llm-deep-dive/efficient-attention-mechanisms/#state-space-models) keep the running state but make the recurrence simple enough to compute in parallel during training, and some recent language models mix such layers with attention.

For time series with modest data, try something simple first. A linear model or boosted trees on recent values and calendar features is a hard baseline to beat.

## Key takeaways

- An embedding table gives each word a learned vector, and words used in similar ways end up close together.
- A recurrent network applies the same weights at every step and carries a hidden state forward.
- Gradients are multiplied once per step, so they fade or explode with distance. Clipping only helps with the second.
- LSTM and GRU change their memory mostly by adding, which preserves gradients for longer. In our test they handled 20 steps and failed at 40.
- An encoder and a decoder can map one sequence to another, but a single summary vector limits what gets through.

The next chapter removes that bottleneck by letting the decoder look back at every word of the input, and then asks whether the recurrence was needed at all.
