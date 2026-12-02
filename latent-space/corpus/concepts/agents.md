---
id: agents
title: AI Agents
date: 2025-01
tags: [technique, tools, reasoning, foundations]
requires: [llm]
status: learning
summary: LLMs that can plan, use tools, and take actions in loops to accomplish goals.
---

# AI Agents

An AI agent is an LLM in a loop — it observes, reasons, acts, and repeats. Unlike a single prompt-response, agents can break down tasks, use tools, and adapt based on results.

## Key ideas

- **Tool use**: agents call functions (search, code execution, APIs) as part of reasoning
- **Planning**: decompose complex goals into steps
- **Memory**: maintain context across actions (short-term in context, long-term in storage)
- **ReAct pattern**: Reason, Act, Observe — interleave thinking with tool calls
- **Multi-agent**: multiple specialised agents collaborating on a task

## Why it matters

This is where AI is headed — from answering questions to doing work. Claude Code is literally an agent. Understanding the pattern helps you build and use them effectively.
