---
id: gru
title: GRU (Gated Recurrent Unit)
date: 2014-09
tags: [architecture, foundations, music]
requires: [rnn]
status: gap
summary: A streamlined recurrent unit with two gates instead of LSTM's three — fewer parameters, comparable performance, faster to train.
---

# GRU (Gated Recurrent Unit)

The GRU (Cho et al., 2014) was introduced alongside the sequence-to-sequence paper as a simpler alternative to LSTMs. It achieves similar performance on most sequence tasks with fewer parameters by merging the LSTM's cell state and hidden state into a single hidden state and reducing three gates to two.

## Key ideas

- **Reset gate** — decides how much of the previous hidden state to forget when computing the candidate new state; allows the unit to drop irrelevant history
- **Update gate** — decides how much of the previous hidden state to keep vs. replace with the new candidate; functions like the combined forget and input gates in an LSTM
- **No separate cell state** — unlike LSTM, GRU carries only h_t; the update gate controls how much long-term information persists directly in the hidden state
- **Fewer parameters** — two gates instead of three means roughly 25% fewer weights per layer; this matters for small datasets and constrained hardware
- **Practical equivalence** — on most NLP and time-series tasks, GRU matches LSTM performance; LSTMs sometimes win on very long sequences where the separate cell state helps

## Why it matters

GRUs are the default drop-in when LSTMs feel over-parameterised. They're common in audio sequence models, polyphonic music generation, and any setting where you want recurrence without the full LSTM machinery. Understanding GRUs clarifies what gates actually do — they're a cleaner lens on the gating concept.
