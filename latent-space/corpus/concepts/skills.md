---
id: skills
title: Skills and Prompting
date: 2025-01
tags: [technique, tools, systems, foundations]
requires: [llm]
relates: [agents, rag]
summary: Directive instruction sets that tell an LLM exactly how to handle a specific task — trigger conditions, step-by-step execution, embedded retrieval context.
---

A skill is a focused, reusable instruction set for an LLM. Good skills are directive (do this, then this), not descriptive (here's some background). They include trigger conditions (when to activate), anti-triggers (when not to), and embedded context (the knowledge the skill needs).

The one-line description is the most important line — it's what the LLM uses to decide relevance. Under 200 lines forces discipline. Anti-triggers matter as much as triggers.

Human-written skills outperform AI-generated ones when the author has hands-on domain experience — the AI version tends to bloat with caveats and miss edge cases the builder caught from actually using the system.
