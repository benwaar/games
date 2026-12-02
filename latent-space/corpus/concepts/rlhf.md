---
id: rlhf
title: RLHF (Reinforcement Learning from Human Feedback)
date: 2022-01
tags: [technique, alignment, foundations]
requires: [reinforcement-learning, llm]
status: gap
summary: Fine-tuning LLMs to follow human preferences by training a reward model and applying RL.
---

# RLHF (Reinforcement Learning from Human Feedback)

A base LLM knows a lot about language but isn't necessarily helpful, harmless, or honest. RLHF is the technique used to steer it — by learning what humans actually prefer and optimising for that signal.

## Key ideas

- **Preference data**: human annotators compare pairs of model outputs and pick the better one; this is the training signal
- **Reward model**: a separate neural network trained on the preference data to score any model output — predicts which response a human would prefer
- **PPO fine-tuning**: the LLM is treated as a policy; PPO (Proximal Policy Optimisation) updates its weights to maximise the reward model's score while staying close to the original distribution
- **KL penalty**: a constraint that prevents the RL from drifting too far from the base model — without it the model learns to game the reward model
- **Constitutional AI / RLAIF**: variants that use AI-generated feedback instead of (or alongside) human feedback, reducing annotation cost
- **DPO**: Direct Preference Optimisation — a simpler alternative to RLHF that skips the separate reward model and directly optimises on preference pairs

InstructGPT (2022) was the first published result showing RLHF dramatically improved instruction following. ChatGPT built on the same technique.

## Why it matters

RLHF is the bridge between a capable but raw language model and a useful assistant. It's why models follow instructions, refuse harmful requests, and produce coherent multi-turn conversations. Understanding it is essential for anyone thinking about alignment, model deployment, or the gap between capability and behaviour.
