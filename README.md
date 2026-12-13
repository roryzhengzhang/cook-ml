<p align="center">
  <img src="./public/favicon.svg" width="64" height="64" alt="">
</p>

<h1 align="center">Cook ML</h1>

<p align="center">
  <a href="https://cook-ml.com/tutorials/">Read the tutorials</a> ·
  <a href="https://cook-ml.com/notebooks/llm-fundamentals/source/#readme">Browse the code project</a> ·
  <a href="https://cook-ml.com/about/">About</a>
</p>

Cook ML teaches machine learning the way a good recipe teaches cooking. Every ingredient is measured out, every step comes in order, and nothing is left to guesswork. The tutorials start from the fundamentals of large language models and work up to the techniques behind today's frontier systems.

## Why Cook ML

- **Understand why, not just what.** Each method starts from the problem it solves. The explanation builds the intuition first, then the math, so you see why the method works and what it costs.
- **Worked examples you can check by hand.** Ideas are worked through on real numbers, small enough to follow with pencil and paper.
- **One real project from start to finish.** LLM Fundamentals trains and evaluates an 11M-parameter storytelling model from scratch in PyTorch. Chapters link straight to the notebook cells that implement each idea.
- **Figures and step-by-step animations.** Attention, tokenization, parallelism and other mechanisms are drawn and animated one step at a time.
- **Check yourself as you read.** Short question cards let you test your understanding before moving on.
- **Fundamentals tied to frontier models.** The deeper chapters connect each idea to how current open models such as Qwen and DeepSeek are built, trained and served.
- **Deep dives when you want them.** Advanced side topics sit in collapsed sections, so the main path stays readable.

## Tutorials

### [LLM Fundamentals](https://cook-ml.com/tutorials/llm-fundamentals/)

**Start here.** Build a clear mental model of how large language models work, from text to a working assistant.

Tokenization · Language Modeling · Attention · Transformer Block · Pretraining · Post-Training · Inference · Evaluation and Safety · LLM Applications

The [code project](https://cook-ml.com/notebooks/llm-fundamentals/source/#readme) trains a small storytelling model on TinyStories, fine-tunes it to follow instructions, and evaluates it. You can also [download the notebook](./public/notebooks/llm-fundamentals.ipynb).

### [LLM Deep Dive](https://cook-ml.com/tutorials/llm-deep-dive/)

**Go deeper.** Understand how frontier models are built, trained and served at scale.

Efficient Attention · Long Context · Mixture of Experts · Numerics and Stability · Parallelism · Efficient Adaptation · Domain Adaptation · Serving Systems · [Building LLM Benchmarks](./src/content/docs/tutorials/llm-deep-dive/building-llm-benchmarks.md)

### [Training Tool-Using Agent With RL](https://cook-ml.com/tutorials/rl-for-llm-agents/)

**Train an agent.** Build a simulated store and use reinforcement learning to teach a language model agent to complete shirt exchanges, recover from tool failures and learn new policies. A verifier scores each attempt by checking the resulting orders and inventory, not just the reply.

Agent and Environment · Tasks and Verification · Model Baselines · Policy Gradients · GRPO · Multi-Turn Rollouts · Training Systems · Evaluation and Ablations · Continual Learning

### Coming next

- **Agentic System Fundamentals.** Turn a language model into a reliable agent that takes actions to complete real tasks.
- **Design Large-Scale Enterprise Agentic Systems.** Design agentic systems that run reliably and securely at high throughput.

## Feedback

Spotted a mistake or an unclear explanation? [Open an issue](https://github.com/roryzhengzhang/cook-ml/issues) with a link to the chapter or notebook cell.

## License

The code and documentation are available under the [MIT License](LICENSE). [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) and [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) have their own dataset terms.
