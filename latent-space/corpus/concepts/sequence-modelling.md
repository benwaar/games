---
id: sequence-modelling
title: Sequence Modelling
date: 2014-09
tags: [technique, foundations, music]
requires: [rnn, attention]
status: gap
summary: Learning patterns in ordered data — text, audio, time series — by exploiting the structure of sequences.
---

# Sequence Modelling

Sequence modelling is the problem of learning from data where order matters. The input isn't a fixed-size vector — it's a chain of tokens, frames, or time steps, and meaning comes from their arrangement.

## Key ideas

- **Autoregressive models**: predict the next element given all previous ones — the core pattern in language models and music generation
- **RNNs / LSTMs**: process sequences step by step, maintaining hidden state; good for shorter sequences, struggle with long-range dependencies
- **Transformers**: process the full sequence in parallel using attention; every position can attend to every other, solving the long-range dependency problem
- **Conditioning**: sequences can be conditioned on context (a prompt, a chord label, a speaker ID) to steer generation
- **Tokenisation**: raw data must be discretised into tokens before most sequence models can handle it — text uses BPE, audio uses spectral frames or codec tokens
- **Chord progressions as sequences**: a progression like C–Am–F–G is a sequence of symbols with temporal structure — standard seq2seq tools apply directly

## Why it matters

Most interesting real-world data has a temporal or ordered dimension. In signal-hunt, chord progressions are modelled as sequences to predict the next chord given a musical context. In language models, the same machinery generates text token by token. Understanding sequence modelling means understanding the shared backbone under music generation, speech recognition, protein folding, and conversational AI.
