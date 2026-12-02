---
id: rnn
title: Recurrent Neural Networks
date: 1997-01
tags: [architecture, sequences, foundations, music]
requires: [neural-networks]
status: gap
summary: Networks with loops that process sequences by carrying a hidden state forward.
---

# Recurrent Neural Networks

An RNN processes inputs one step at a time, updating a hidden state at each step. The hidden state is a compressed memory of everything seen so far — passed forward and combined with the next input.

## Key ideas

- **Hidden state**: a fixed-size vector that summarises past inputs; updated at each time step
- **Parameter sharing**: the same weights are used at every step — the network "unrolls" through time
- **Vanishing gradients**: in long sequences, gradients shrink as they backpropagate through many steps — early timesteps are effectively forgotten
- **LSTM**: Long Short-Term Memory adds gating mechanisms (input, forget, output gates) to control what gets written, retained, or erased from memory
- **GRU**: Gated Recurrent Unit — a simpler two-gate variant of LSTM, often comparable performance
- **Bidirectional RNNs**: run a second RNN backwards; lets the model see future context too

Vanilla RNNs work in theory but fail in practice for sequences longer than ~20 steps. LSTMs and GRUs were the standard solution from roughly 1997–2017.

## Why it matters

Transformers have mostly replaced RNNs for NLP — attention handles long-range dependencies better and parallelises across the sequence. But RNNs still appear in edge/embedded systems where compute is tight, and understanding them is essential context for why transformers were such a leap.

The concept of sequence modelling with state carries forward to SSMs (State Space Models), which are seeing a revival as efficient transformer alternatives.
