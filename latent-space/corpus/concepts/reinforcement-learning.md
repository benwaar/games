---
id: reinforcement-learning
title: Reinforcement Learning
date: 2015-01
tags: [technique, agents, games]
requires: [neural-networks]
status: gap
summary: Learning by trial and error — an agent acts in an environment and optimises for cumulative reward.
---

# Reinforcement Learning

RL frames learning as sequential decision-making. An agent observes a state, takes an action, receives a reward, and observes the next state. The goal is to learn a policy — a mapping from states to actions — that maximises total reward over time.

## Key ideas

- **MDP**: Markov Decision Process — the formal framework (states, actions, transitions, rewards, discount factor)
- **Policy**: the agent's behaviour function — maps observations to action probabilities
- **Value function**: expected cumulative reward from a state; used to evaluate how good a situation is
- **Q-learning**: learn Q(s, a) — the value of taking action a in state s — without a model of the environment
- **DQN**: Deep Q-Network (Mnih et al, 2015) — Q-learning with a neural network approximating Q; played Atari games at human level
- **Policy gradients**: optimise the policy directly by ascending the gradient of expected reward — REINFORCE, PPO, A3C
- **Exploration vs exploitation**: the core tension — the agent must try new actions to learn, but exploit known good ones to earn reward

## Why it matters

RL is behind some of the most striking AI results: AlphaGo, OpenAI Five (Dota 2), Gemini's game play. It also powers robotics, recommendation systems, and RLHF — the technique that aligns large language models.

Directly relevant to the lipu project, where the agent learns through interaction with a game environment.
