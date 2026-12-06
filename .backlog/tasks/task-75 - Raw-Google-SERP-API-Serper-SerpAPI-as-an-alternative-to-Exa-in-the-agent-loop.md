---
id: TASK-75
title: Raw Google SERP API (Serper/SerpAPI) as an alternative to Exa in the agent loop
status: To Do
assignee: []
created_date: '2026-12-06 02:59'
labels:
  - research
  - cost
  - recorded-not-built
dependencies: []
priority: low
type: task
ordinal: 91000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Evaluate replacing or complementing Exa (`search_web`) in the agentic research loop with a raw Google SERP API (such as Serper or SerpAPI, roughly $0.001-$0.005/query with no subagent LLM call) to get raw Google index access without paying for a Gemini grounded-search subagent inside the loop.

Operator preference (2026-12-05): keep AskNews for unique news coverage and keep Stage 1 OpenAI + Gemini search for breadth; raw Google SERP is preferred in principle over Exa for exact-keyword/breaking-news recall, but migration is low priority until trace review surfaces concrete Exa recall gaps.
<!-- SECTION:DESCRIPTION:END -->
