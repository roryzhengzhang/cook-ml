---
title: "Reinforcement Learning Fundamentals"
description: "How agents learn to make decisions, from bandits and value functions to deep RL, offline data, learned models and human feedback."
sidebar:
  order: 0
  label: "Overview"
lastUpdated: 2026-12-31
---

Reinforcement learning is about learning to act from rewards, often when the consequences arrive much later. This tutorial builds it up one idea at a time, from what the problem is to the methods behind game-playing programs, robots and language model training.

It opens with an introduction to the whole field, covering what an agent is, what it learns and why learning from rewards is hard. Four parts follow. The foundations use problems small enough to keep every value in a table, and the worked examples can be checked by hand. Deep RL brings in neural networks for larger problems. The third part looks at other sources of experience and reward, and the last one at harder problems and real projects. The plots come from experiments small enough to run on a laptop.

The introduction needs no math. The foundations need some Python and basic probability. From chapter 7 on, it helps to know how a neural network is trained and to have seen a little PyTorch.

## Introduction

| Chapter | What it covers |
| --- | --- |
| [1. Introduction to Reinforcement Learning](/tutorials/rl-fundamentals/introduction/) | What RL is, where it is used, what makes it hard, and how the methods fit together |

## Foundations

| Chapter | What it covers |
| --- | --- |
| [2. Multi-Armed Bandits](/tutorials/rl-fundamentals/multi-armed-bandits/) | One repeated choice, and when to try something new |
| [3. Markov Decision Processes](/tutorials/rl-fundamentals/markov-decision-processes/) | States, actions, returns and values for decisions with lasting effects |
| [4. Dynamic Programming](/tutorials/rl-fundamentals/dynamic-programming/) | Computing the best policy when the environment is known |
| [5. Learning From Experience](/tutorials/rl-fundamentals/learning-from-experience/) | Estimating values from episodes when it isn't |
| [6. Q-Learning](/tutorials/rl-fundamentals/q-learning/) | Learning to act, on-policy and off-policy |

## Deep RL

| Chapter | What it covers |
| --- | --- |
| [7. Deep Q-Networks](/tutorials/rl-fundamentals/deep-q-networks/) | Replacing the table with a network and keeping it stable |
| [8. Policy Gradients](/tutorials/rl-fundamentals/policy-gradients/) | Improving the policy directly |
| [9. Actor-Critic Methods](/tutorials/rl-fundamentals/actor-critic/) | Using a learned value function to judge actions |
| [10. Proximal Policy Optimization](/tutorials/rl-fundamentals/ppo/) | Getting several safe updates from each batch |
| [11. Continuous Control](/tutorials/rl-fundamentals/continuous-control/) | Learning from old data when actions are continuous |

## Data, models and rewards

| Chapter | What it covers |
| --- | --- |
| [12. Imitation Learning](/tutorials/rl-fundamentals/imitation-learning/) | Copying an expert, and why small errors grow |
| [13. Offline RL](/tutorials/rl-fundamentals/offline-rl/) | Improving on a fixed log of past decisions |
| [14. Model-Based RL](/tutorials/rl-fundamentals/model-based-rl/) | Learning how the world responds and planning with it |
| [15. Reward Learning](/tutorials/rl-fundamentals/reward-learning/) | Learning what people want from examples and comparisons |

## Broader problems

| Chapter | What it covers |
| --- | --- |
| [16. Exploration](/tutorials/rl-fundamentals/exploration/) | Finding rewards that random behavior never reaches |
| [17. Goals, Tasks and Hierarchy](/tutorials/rl-fundamentals/goals-and-tasks/) | Sharing what was learned across goals, tasks and simulators |
| [18. RL in Practice](/tutorials/rl-fundamentals/rl-in-practice/) | Framing, debugging, and results that hold up |

## Practice

| Chapter | What it covers |
| --- | --- |
| [19. Hands-On Projects](/tutorials/rl-fundamentals/hands-on-projects/) | Courses, exercises and environments for training agents yourself |

## Sources

The order of topics draws on several standard courses and books. The foundations follow Sutton and Barto's [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) and David Silver's [lectures](https://davidstarsilver.wordpress.com/teaching/). The later chapters cover much of the ground of Stanford's [CS224R](https://cs224r.stanford.edu/) and [CS234](https://web.stanford.edu/class/cs234/), Berkeley's [CS 185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) and OpenAI's [Spinning Up](https://spinningup.openai.com/en/latest/). The explanations, code and experiments were made for this tutorial.

## Related tutorials

[Training Tool-Using Agent With RL](/tutorials/rl-for-llm-agents/) applies policy gradients to a language model that handles store exchanges. [LLM Fundamentals](/tutorials/llm-fundamentals/) explains the models themselves, including [post-training](/tutorials/llm-fundamentals/post-training-from-base-model-to-assistant/).
