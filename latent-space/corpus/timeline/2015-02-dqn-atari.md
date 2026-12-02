---
id: dqn-atari
title: "DQN — Playing Atari with Deep RL"
date: 2015-02
tags: [paper, reinforcement-learning, atari, games]
relates: [reinforcement-learning, cnn, neural-networks]
summary: DeepMind's DQN learns to play Atari games at human level from raw pixels, published in Nature.
---

# DQN — Playing Atari with Deep RL (2015)

DeepMind published "Human-level control through deep reinforcement learning" in Nature. The Deep Q-Network (DQN) combined Q-learning with a convolutional neural network that takes raw game pixels as input. Two key stabilising techniques made training work: experience replay (storing and randomly sampling past transitions) and a separate target network updated periodically.

DQN learned to play 49 Atari games from scratch, reaching or exceeding human performance on the majority without any game-specific features.

## Impact

- First demonstration that deep RL could learn complex behaviours from raw sensory input
- Experience replay and target networks became standard components in value-based RL
- Kicked off intense research interest in deep reinforcement learning
- Nature publication brought RL to a broader scientific audience
