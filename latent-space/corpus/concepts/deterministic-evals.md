---
id: deterministic-evals
title: Deterministic Evals
date: 2025-01
tags: [technique, tools, systems, foundations]
requires: [evaluation]
relates: [agents]
summary: Evaluation with exact input/output pairs — binary pass/fail, no subjective judgement. The gate an agent iterates against.
---

Deterministic evals use exact expected outputs to score LLM behaviour. If the answer is wrong, it's wrong — no interpretation needed. This makes them ideal as agent loop gates: iterate until green, not until it feels done.

LLM-as-judge evals are subjective — the judge can be wrong, inconsistent, or gamed. Deterministic evals remove that failure mode entirely. The tradeoff is they only work for tasks with objectively correct answers (encoding, math, structured output).

The eval suite also catches regressions — when a change to a skill or prompt breaks previously passing cases, the suite flags it immediately.
