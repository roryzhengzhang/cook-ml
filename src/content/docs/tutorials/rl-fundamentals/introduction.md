---
title: "Introduction to Reinforcement Learning"
description: "What reinforcement learning is: learning from rewards, the agent loop, returns, policies, values and models, what makes it hard, and how the methods fit together."
sidebar:
  order: 1
  label: "Introduction to RL"
lastUpdated: 2026-12-31
---

Some skills are hard to teach by showing the right answer. Nobody can write down the exact muscle movements for riding a bicycle, and the rider couldn't follow them anyway. People learn by trying, noticing what happened and adjusting. A wobble or a fall says something went wrong, though it doesn't say which movement caused it.

Reinforcement learning gives a program the same way to learn. The program acts, receives a score for how things went, and gradually shifts toward behavior that scores better. That makes it useful for tasks where we can recognize a good result without knowing the steps that lead there.

This chapter gives an overview of the field before any of the algorithms. It covers what kind of problem reinforcement learning solves, what an agent actually learns, and why learning this way is difficult. Those difficulties explain why there are so many methods, and the last section shows where each one appears in the tutorial.

## Learning from rewards

Most machine learning starts from a dataset that already contains the answers. In [supervised learning](/tutorials/machine-learning-basics/learning-from-data/), every example comes with a label, and the model learns to predict it. This breaks down when the task is a long run of decisions. Labeling every position in a chess game with its best move would take an expert at least as good as the player we want, and a great deal of their time.

Scoring the result is often much easier. Anyone who knows the rules can tell who won the game. **Reinforcement learning**, or RL, is learning how to act from scores like this one. The score is a number called the **reward**, and the learner tries to collect as much of it as it can over time.

A reward carries less information than a label. It says how good the outcome was, and it leaves open what would have been better. The learner has to find that out by trying something else.

| | Supervised learning | Unsupervised learning | Reinforcement learning |
| --- | --- | --- | --- |
| What it learns from | Examples with correct answers | Examples without answers | Rewards for its own actions |
| What it produces | A prediction | Structure in the data, such as groups | A way of choosing actions |
| Where the data comes from | Usually collected beforehand | Usually collected beforehand | Usually the learner's own behavior |
| Example | Deciding whether an email is spam | Grouping similar customers | Playing chess |

The third row has a large effect on everything that follows. A spam filter's guess doesn't change which emails arrive next. A chess player's move decides which positions it will see for the rest of the game, and so it also decides what there is to learn from.

## Uses of reinforcement learning

Tasks that suit RL tend to share two features. They involve many decisions that affect one another, and someone can score the outcome. Games have both, and a program can play millions of them cheaply, which is why so much of the early progress happened there.

- **Board games.** [TD-Gammon](https://doi.org/10.1145/203330.203343) learned backgammon in the early 1990s by playing against itself, and came close to the best human players. [AlphaGo](https://doi.org/10.1038/nature16961) first learned Go from human games and then improved through self-play. In 2016 it beat Lee Sedol, one of the world's strongest players, by four games to one.
- **Video games.** A single [learning method](https://doi.org/10.1038/nature14236) with the same settings was trained separately on 49 Atari games. It saw only the screen and the score, and on 29 of them it reached at least 75% of a professional human tester's score.
- **Robots.** A [robot hand](https://arxiv.org/abs/1808.00177) learned to turn a block to a requested position. All of its practice took place in simulation, where dropping the block costs nothing.
- **Language models.** People rank several answers to the same prompt, a second model learns to predict which ones they prefer, and its score becomes the reward. [InstructGPT](https://arxiv.org/abs/2203.02155) first learned from answers written by people and was then improved this way. Many chat assistants are trained with some version of the same idea.

All four can be described with the same few parts.

## The agent loop

To use one method on a game and on a robot, we need a description that fits both. RL splits every problem into two sides. The **agent** is the part that makes decisions and learns. The **environment** is everything the agent has to deal with, such as the board, the opponent or the floor under a robot.

The two sides take turns. The environment presents a situation, which is called the **state**. The agent picks an **action**, and the environment responds with a reward and a new state.

![The reinforcement learning loop](/images/rl-fundamentals/19r-learning-loop.png)

| Problem | State | Action | Reward |
| --- | --- | --- | --- |
| Chess | The position on the board | A legal move | 1 for a win, 0 for a draw, −1 for a loss |
| Walking robot | Joint angles, speeds and balance | How hard each motor pushes | Distance covered, minus the energy used |
| Heating a building | Temperatures, weather and time of day | Heater settings | Minus the energy cost and the discomfort |
| Language model | The prompt and the text so far | The next token | A score for the finished answer |

One run from start to finish is an **episode**, such as one game of chess or one written answer. Heating a building has no natural end, so the loop simply keeps going.

Drawing the line between the two sides takes some care. A robot's motors belong to its body, yet they count as part of the environment, because the agent can only send them a command and see what happens. The reward sits outside the agent too. If the agent could set its own score, it would have no reason to do the task.

## Rewards and returns

An action that pays off right away can still be a bad choice. In chess, capturing a piece feels like progress and sometimes walks straight into a trap. Going the other way, a heating system that starts early spends energy now and has a warm building when people arrive.

For this reason the agent's goal is stated in terms of the total. The rewards collected from some moment onward add up to the **return**, and the agent tries to make it as large as possible on average. A single reward only matters for what it adds to that total. Many problems also count distant rewards a little less than near ones, and the chapter on decision processes explains how.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/introduction/#rewards-and-returns" data-from="The reward should describe" data-to="even lose while doing so.">Why is it risky to give a chess agent extra reward for capturing pieces?</p>
</aside>

Choosing the rewards is our job, and the agent will take them literally. The reward should describe the result we want. Guesses about how to get there can backfire. A chess agent that earns points for captures may learn to collect pieces before finishing the game, or even lose while doing so.

## Learning by trial and error

It may seem surprising that a score alone is enough to learn from. A small experiment shows that it can be. A robot has to cross a storeroom from the start to the goal. Every move gives a reward of −1, and a move onto the wet floor in the middle gives −5. We'll call these costs of 1 and 5. At each step the robot can go up, down, left or right, and bumping into a shelf or a wall wastes the move. It is never told where the goal is or that the floor is wet.

Here are three attempts by the same robot. Grey squares are shelves and blue squares are wet.

![Routes taken by one robot as it learns](/images/rl-fundamentals/19r-learning-a-route.png)

The first attempt is mostly wandering. By the tenth, the robot has found a good way around. It still takes one step toward the wet floor and back, and it bumps into walls or shelves seven times, which the drawing can't show. By the fiftieth attempt it takes the long way around in 10 moves, for a total of −10. The straight line through the middle needs only 6 moves, but three of them land on wet floor and the total comes to −18.

The improvement comes from estimates. For each square and direction, the robot keeps a guess of how much the rest of the trip will cost from there, and each move corrects one of those guesses a little.

Nobody told the robot to avoid the wet floor. That behavior came out of the rewards, and with a cost of 2 for a wet square the straight line would have been better.

One robot could have been lucky, so we trained 500 of them separately and averaged their scores.

![Total reward per attempt, averaged over 500 robots](/images/rl-fundamentals/19r-learning-curve.png)

The average rises from about −134 on the first attempt to about −11 by the hundredth. It stays just below the best possible −10 because these robots still make one move in ten at random, in case there is something better to find. With the random moves turned off after 300 attempts, all 500 robots take a best route.

The method behind this is Q-learning, which has [its own chapter](/tutorials/rl-fundamentals/q-learning/). Even in a room this small, the robots needed dozens of attempts. The need for so much experience is one of the main weaknesses of RL.

## Policies, values and models

The experiment leaves open what exactly an agent should store as it learns. There are three common answers, and most RL methods are built from one or more of them.

- A **policy** is a rule for choosing an action in each state. For the robot, it says which way to go from every square.
- A **value function** predicts how much reward is still to come. It tells the robot that one square is 4 moves from the goal and another is 9, so it can head for the better one.
- A **model** predicts what the environment will do next. With one, the robot could work out a route in its head before moving.

The policy is what the agent needs in the end. Values and models are ways of getting a good one, and they give the main families of methods.

| What is learned | How it leads to good actions | Chapters |
| --- | --- | --- |
| Nothing, because the environment is fully known | The best policy is calculated | 4 |
| Values | The agent picks the action with the highest value | 5, 6, 7 |
| A policy | The policy is adjusted directly to raise the return | 8 |
| A policy and values | The values judge the policy's actions, which guides its updates | 9, 10, 11 |
| A model | The agent plans or practices inside the model | 14 |

Chapter 5 covers how values are estimated, and chapters 6 and 7 use them to act. The chapters missing from the table deal with questions that cut across the families, such as how to explore and where the data and rewards come from.

The storeroom robot belongs to the second row. No family wins everywhere. Picking the highest value is easy with four directions, and awkward when the action is how hard to push a motor, since there are endlessly many options to compare. A learned policy handles that well but usually needs more experience.

## Main difficulties

If learning from rewards always went as smoothly as in the storeroom, this would be a short tutorial. Larger problems run into several difficulties, and most of the later chapters exist because of one of them.

<aside class="cm-iq" aria-label="Check yourself">
<p data-answer="/tutorials/rl-fundamentals/introduction/#main-difficulties" data-from="The reward may arrive long after" data-to="lost the game.">What is the credit assignment problem?</p>
</aside>

**Exploration.** The agent only learns about actions it has tried. If it settles on the first thing that works, it may never find something better. Trying new things costs reward in the meantime, so it has to strike a balance.

**Credit assignment.** The reward may arrive long after the action that earned it. A chess player who loses on move 60 might have made the mistake on move 20, and the final score doesn't say which move lost the game.

**Large problems.** The storeroom has 27 open squares, so the robot can keep a number for every one. Chess has far more positions than any computer could store. The agent then has to generalize from situations it has seen to similar ones, usually with a neural network, and that can make learning unstable.

**Costly experience.** A simulated robot can fall a million times. A real one breaks, and a hospital can't try out random treatments to see what happens. In such cases the agent has to get more out of each attempt, or learn from records of what others did.

**Reward design.** For some tasks we know a good result when we see it and can't turn it into a formula. A helpful answer or a comfortable ride is like that, and a rough formula invites the agent to exploit its gaps.

Because of these costs, RL isn't the first thing to try on every problem. When correct answers are available, supervised learning is usually simpler and needs less data. When the rules are fully known and the problem is small, the best plan can be calculated without any learning.

## Organization of the tutorial

The chapters take on the difficulties roughly one at a time, starting with the smallest problem that has any of them.

| Part | Chapters | What it adds |
| --- | --- | --- |
| Foundations | [2](/tutorials/rl-fundamentals/multi-armed-bandits/) to [6](/tutorials/rl-fundamentals/q-learning/) | Exploration first, then delayed rewards, in problems small enough for a table |
| Deep RL | [7](/tutorials/rl-fundamentals/deep-q-networks/) to [11](/tutorials/rl-fundamentals/continuous-control/) | Neural networks for large problems, and methods that learn the policy directly |
| Data, models and rewards | [12](/tutorials/rl-fundamentals/imitation-learning/) to [15](/tutorials/rl-fundamentals/reward-learning/) | Learning from demonstrations, old records, a learned model or human preferences |
| Broader problems | [16](/tutorials/rl-fundamentals/exploration/) to [18](/tutorials/rl-fundamentals/rl-in-practice/) | Rewards that are hard to find, many goals at once, and running real projects |

The foundations begin with a situation that never changes. That removes delayed consequences and leaves exploration on its own, which makes it easier to study. Chapter 3 then brings the changing states back and gives exact definitions of the terms introduced here. Chapters 4 to 6 build up to the method the storeroom robot used.

## Key takeaways

- Reinforcement learning is learning how to act from rewards. It suits tasks where a result can be scored but nobody can supply the right action at each step.
- The agent sees a state, chooses an action, and gets back a reward and a new state. Its actions influence what data it learns from.
- The goal is a high return, which is the total reward over time. An action with a good immediate reward can still be the wrong one.
- A policy chooses actions, a value function predicts future reward, and a model predicts what the environment will do. Families of methods differ in which of these they learn.
- Exploration, delayed credit, large problems, costly experience and reward design are the main sources of difficulty.

The next chapter takes up exploration by itself, with one decision repeated many times.
