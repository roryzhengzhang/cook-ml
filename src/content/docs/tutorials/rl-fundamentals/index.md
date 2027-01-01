---
title: "Reinforcement Learning Fundamentals"
description: "How agents learn to make decisions, from bandits and value functions to deep RL, offline data, learned models and human feedback."
sidebar:
  order: 0
  label: "Overview"
lastUpdated: 2026-12-31
---

Reinforcement learning is about decisions whose consequences arrive later. This tutorial builds it up one idea at a time, from a single repeated choice to the methods behind game-playing programs, robots and language model training.

The early chapters each remove an assumption that the previous one relied on. Later ones improve on those methods or look at a new kind of problem. The first five use problems small enough to keep every value in a table, and the worked examples can be checked by hand. Neural networks come in after that, once it's clear what they are being asked to learn. The plots come from experiments small enough to run on a laptop.

The early chapters need some Python and basic probability. From chapter 6 on, it helps to know how a neural network is trained and to have seen a little PyTorch.

## Foundations

| Chapter | What it covers |
| --- | --- |
| [1. Multi-Armed Bandits](/tutorials/rl-fundamentals/multi-armed-bandits/) | One repeated choice, and when to try something new |
| [2. Markov Decision Processes](/tutorials/rl-fundamentals/markov-decision-processes/) | States, actions, returns and values for decisions with lasting effects |
| [3. Dynamic Programming](/tutorials/rl-fundamentals/dynamic-programming/) | Computing the best policy when the environment is known |
| [4. Learning From Experience](/tutorials/rl-fundamentals/learning-from-experience/) | Estimating values from episodes when it isn't |
| [5. Q-Learning](/tutorials/rl-fundamentals/q-learning/) | Learning to act, on-policy and off-policy |

## Deep RL

| Chapter | What it covers |
| --- | --- |
| [6. Deep Q-Networks](/tutorials/rl-fundamentals/deep-q-networks/) | Replacing the table with a network and keeping it stable |
| [7. Policy Gradients](/tutorials/rl-fundamentals/policy-gradients/) | Improving the policy directly |
| [8. Actor-Critic Methods](/tutorials/rl-fundamentals/actor-critic/) | Using a learned value function to judge actions |
| [9. Proximal Policy Optimization](/tutorials/rl-fundamentals/ppo/) | Getting several safe updates from each batch |
| [10. Continuous Control](/tutorials/rl-fundamentals/continuous-control/) | Learning from old data when actions are continuous |

## Data, models and rewards

| Chapter | What it covers |
| --- | --- |
| [11. Imitation Learning](/tutorials/rl-fundamentals/imitation-learning/) | Copying an expert, and why small errors grow |
| [12. Offline RL](/tutorials/rl-fundamentals/offline-rl/) | Improving on a fixed log of past decisions |
| [13. Model-Based RL](/tutorials/rl-fundamentals/model-based-rl/) | Learning how the world responds and planning with it |
| [14. Reward Learning](/tutorials/rl-fundamentals/reward-learning/) | Learning what people want from examples and comparisons |

## Broader problems

| Chapter | What it covers |
| --- | --- |
| [15. Exploration](/tutorials/rl-fundamentals/exploration/) | Finding rewards that random behavior never reaches |
| [16. Goals, Tasks and Hierarchy](/tutorials/rl-fundamentals/goals-and-tasks/) | Sharing what was learned across goals, tasks and simulators |
| [17. RL in Practice](/tutorials/rl-fundamentals/rl-in-practice/) | Framing, debugging, and results that hold up |

## Sources

The order of topics draws on several standard courses and books. The foundations follow Sutton and Barto's [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) and David Silver's [lectures](https://davidstarsilver.wordpress.com/teaching/). The later chapters cover much of the ground of Stanford's [CS224R](https://cs224r.stanford.edu/) and [CS234](https://web.stanford.edu/class/cs234/), Berkeley's [CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) and OpenAI's [Spinning Up](https://spinningup.openai.com/en/latest/). The explanations, code and experiments were made for this tutorial.

## Related tutorials

[Training Tool-Using Agent With RL](/tutorials/rl-for-llm-agents/) applies policy gradients to a language model that handles store exchanges. [LLM Fundamentals](/tutorials/llm-fundamentals/) explains the models themselves, including [post-training](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/).
