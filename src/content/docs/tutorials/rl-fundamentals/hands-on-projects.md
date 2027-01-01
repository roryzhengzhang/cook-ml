---
title: "Hands-On Projects"
description: "Courses, exercises and environments for practicing reinforcement learning, from a Q-table to simulated robots."
sidebar:
  order: 19
  label: "Hands-On Projects"
lastUpdated: 2027-01-01
---

Reinforcement learning is known for being hard to debug. An agent that doesn't learn may have a bug, a poor reward, or simply an unlucky random seed. You learn to tell these apart by running small experiments where you already know what should happen.

The projects in this chapter begin with that kind of experiment and end with robots and large-scale training. Some of the classics haven't been updated for a while, and we say so where it matters. Everything was checked in January 2027, and all of it is free to use.

## Where to start

| If you want to | Start with | Equipment |
| --- | --- | --- |
| Write your first agent | [Blackjack with Q-learning](https://gymnasium.farama.org/tutorials/training_agents/blackjack_q_learning/) | Laptop |
| Follow a guided course | [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course) | Colab |
| Read a complete, correct algorithm | [CleanRL](https://docs.cleanrl.dev/) | Laptop for the small tasks |
| Work through demanding assignments | [CS 185/285 homework](https://rail.eecs.berkeley.edu/deeprlcourse/) | Laptop, then a GPU |

## First agents

These use tables or very small networks, so each run takes seconds or minutes.

- **[Gymnasium tutorials](https://gymnasium.farama.org/)** (classic, laptop). Gymnasium is the standard library of RL environments. Start with the Blackjack tutorial, which goes with our chapter on [Q-Learning](/tutorials/rl-fundamentals/q-learning/). Then follow the guide to [creating a custom environment](https://gymnasium.farama.org/introduction/create_custom_env/), where you have to choose the observations, actions and rewards yourself.
- **[Code for Sutton and Barto's book](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction)** (classic, laptop). This repository reproduces the figures in *Reinforcement Learning: An Introduction*, including the bandit, gridworld and cliff-walking experiments. Pick a figure, write your own version, and check that your curve has the same shape.

## Deep RL

- **[Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course)** (classic, Colab). You train agents for games and simple control tasks, and you write some of the algorithms yourself. The course is now in low maintenance. Its leaderboard and the agent-against-agent challenge no longer work, but the lessons and the other exercises do.
- **[Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/)** (classic, laptop). OpenAI's guide is still one of the clearest short introductions to policy gradients, PPO and SAC. Its code hasn't changed since 2024 and depends on old packages, so use it for the explanations and the [exercises](https://spinningup.openai.com/en/latest/spinningup/exercises.html), and run current code from CleanRL.
- **[CleanRL](https://docs.cleanrl.dev/)** (classic, laptop or one GPU). Each algorithm sits in a single file with every detail visible. Read its PPO next to our chapter on [Proximal Policy Optimization](/tutorials/rl-fundamentals/ppo/), then remove one detail, such as advantage normalization, and compare several seeds.
- **[CS 185/285 homework](https://github.com/berkeleydeeprlcourse/homework_spring2026)** (classic, updated each year). Berkeley's five assignments cover imitation learning, policy gradients, Q-learning with actor-critic methods, RL for language models, and offline RL. The [course page](https://rail.eecs.berkeley.edu/deeprlcourse/) has the lectures. The language model assignment expects a large rented GPU.
- **[ARENA reinforcement learning chapter](https://learn.arena.education/chapter2_rl/)** (recent, GPU for the later parts). You write bandits, DQN and PPO with tests for each step, then go on to reward hacking, RLHF and AlphaZero. It gives you more help than the Berkeley homework.

## Learning from recorded data

- **[Minari](https://minari.farama.org/)** with **[CORL](https://github.com/corl-team/CORL)** (one GPU). Minari provides recorded datasets for [offline RL](/tutorials/rl-fundamentals/offline-rl/), and CORL has single-file versions of the main algorithms. CORL was last updated in 2024 and uses older datasets, so expect some setup work. Start with [behavior cloning](/tutorials/rl-fundamentals/imitation-learning/), and then see whether an offline method does better on the same data.

## Robots and large-scale training

- **[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)** with **[RL Zoo](https://github.com/DLR-RM/rl-baselines3-zoo)** (classic, laptop or one GPU). When you care about the task more than the algorithm, use this tested library and its tuned settings. It also gives you a baseline to compare your own code with.
- **[MuJoCo Playground](https://playground.mujoco.org/)** (recent, browser or GPU). Google DeepMind's collection of robot tasks simulates many copies of the world at once. Its cartpole example trains in about a minute on a CPU, and the notebook runs in Colab. It goes with [Continuous Control](/tutorials/rl-fundamentals/continuous-control/).
- **[LeRobot](https://huggingface.co/docs/lerobot/index)** (recent, GPU, optional robot arm). It provides datasets, models and tools for real robots, and most of its policies learn by [imitation](/tutorials/rl-fundamentals/imitation-learning/). You can train on public recordings without owning any hardware.
- **[PufferLib](https://github.com/PufferAI/PufferLib)** (recent, one GPU). Its environments are written to run extremely fast, so a small game can be trained in seconds. That makes it practical to repeat an experiment with many seeds.

## A project of your own

Turn a small game or decision you know well into a Gymnasium environment. Before you train anything, write a random agent and a simple rule-based one. They tell you what a bad score and a decent score look like.

Then train a standard algorithm with at least five random seeds and plot every run. If the agent finds a way to score well without doing what you wanted, keep that version. You'll learn a lot from working out how the reward allowed it. [RL in Practice](/tutorials/rl-fundamentals/rl-in-practice/) has a fuller checklist.
