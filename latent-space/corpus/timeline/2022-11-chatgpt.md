---
id: chatgpt
title: "ChatGPT"
date: 2022-11
tags: [product, llm, alignment, foundations]
relates: [llm, transformers, reinforcement-learning]
summary: OpenAI releases ChatGPT, bringing LLMs to a mass audience and demonstrating RLHF as an alignment technique.
---

# ChatGPT (2022)

OpenAI released ChatGPT in November 2022. It is a GPT-3.5-based model fine-tuned using Reinforcement Learning from Human Feedback (RLHF): a reward model is trained on human preference rankings between model outputs, then the LLM is fine-tuned via PPO to maximise that reward. The result is a model that follows instructions, declines harmful requests, and maintains multi-turn dialogue.

ChatGPT reached one million users in five days and 100 million in two months.

## Impact

- Demonstrated that RLHF substantially improves instruction-following and reduces harmful outputs
- Brought LLMs to mainstream public awareness and triggered industry-wide investment
- Established the chat interface as the dominant paradigm for LLM interaction
- Accelerated development of competing models: Gemini, Claude, Llama, Mistral
