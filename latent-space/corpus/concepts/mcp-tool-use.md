---
id: mcp-tool-use
title: MCP Tool Use
date: 2025-01
tags: [technique, tools, systems, foundations]
requires: [llm, agents]
relates: [rag]
summary: Exposing deterministic functions as LLM-callable tools via the Model Context Protocol — the LLM decides when to call, code handles execution.
---

MCP (Model Context Protocol) lets an LLM call external tools instead of reasoning through problems it can't solve reliably. The LLM handles intent recognition and orchestration; deterministic code handles execution.

The key insight is separation of concerns: the LLM is good at understanding what the user wants, but bad at bit math, date arithmetic, and protocol encoding. A tool call delegates the hard part to code that's guaranteed to be correct.

Tool design matters — the tool's name and description are what the LLM uses to decide relevance. A vague description means the tool gets called when it shouldn't, or missed when it should.
