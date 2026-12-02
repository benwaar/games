---
id: game-trees
title: Game Trees & Search
date: 2024-01
tags: [games, technique, foundations]
requires: [reinforcement-learning]
relates: [agents]
status: gap
summary: Minimax, alpha-beta pruning, and Monte Carlo Tree Search — how AI explores possible futures in turn-based games.
---

# Game Trees & Search

A game tree is a graph where each node is a game state and each edge is a move. AI players search this tree to find the best action — the one that leads to a winning leaf node.

## Key ideas

- **Minimax**: the maximising player picks the move that maximises the outcome; the minimising player picks the move that minimises it — search alternates between the two
- **Depth limit**: real games have huge trees; search is capped at a depth, then a heuristic evaluation function scores the leaf node
- **Alpha-beta pruning**: a search optimisation that prunes branches guaranteed to be worse than already-found options — same result as minimax, much faster
- **Monte Carlo Tree Search (MCTS)**: instead of evaluating all branches, roll out random games from each node and use win rates to guide search; scales better than minimax for large branching factors
- **UCB1 (Upper Confidence Bound)**: the selection policy in MCTS that balances exploitation (visit promising nodes) with exploration (visit under-explored nodes)
- **AlphaGo / AlphaZero**: combined MCTS with a neural network — the net replaces the hand-crafted evaluation function and rollout policy, achieving superhuman play

## Why it matters

Game trees are the original AI technique and still the backbone of competitive game AI. Understanding minimax and MCTS explains how board game bots work, why chess engines are "looking ahead", and why AlphaGo was such a breakthrough. Reinforcement learning builds on these ideas — the value function in RL is essentially a learned version of the minimax evaluation function.
