---
id: TASK-79.4
title: Replace mandatory planning and conclusion with ordinary research turns
status: Done
assignee: []
created_date: '2026-12-12 05:30'
updated_date: '2026-12-12 06:11'
labels:
  - research
  - prompts
  - timing
dependencies:
  - TASK-79.3
parent_task_id: TASK-79
priority: high
type: task
ordinal: 99000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace set_research_plan, record_findings and conclude with ordinary tool calls and a normal assistant response. Keep the private pre-research forecast. Remove gap IDs, call floors, progress accounting, conclusion retries and no-action nudge. Do not rewrite the driver's conversation prefix. Give the actual rules, briefing, time, files, tools and a short instruction. Encourage checking material uncertainties at primary sources, seeking contrary evidence, and showing useful quantities and caveats. Let the agent choose its approach and finish immediately if warranted.

Ask it to think through the forecast and explore scenarios freely. Keep its own probabilities, preferred curve and intended submission for the separate forecast turn. Source odds, frequencies and conditional model results are welcome. Every research exchange is visible. Avoid language policing.

Change research/agentic/dispatch.py:189, agentic/loop.py:591, agentic_gap_fill.py:117 and gap_fill_stages.py:85 together. Preserve cost and deadline controls including parallel batches. Reserve a write-up response when approaching limits without adding a call to an already completed answer.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A first-turn tool call works without planning. A normal nonempty answer with zero calls completes successfully, appears once and does not invoke fallback. A model can finish after any useful investigation.
- [x] #2 Distinguish a short answer, empty response, refusal, length cutoff, timeout and transport error. Recover within existing budgets when there is no usable work. No retry depends on report content or evidence.
- [x] #3 Outer cancellation retains visible progress and completed results, identifies unfinished calls and leaves a valid continuation without delaying publication. No partial draft enters the public comment.
- [x] #4 Ask for the private initial forecast alongside the first tools. Omission or parse failure never blocks research. Preserve the existing paid-route limits, fast path and model-specific continuation cache behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Suggested instruction, to adapt without a wording test.

Help the forecasters answer the question under its exact resolution rules. Investigate what could change their judgment. When a current reading or rule matters, check the original source if the briefing leaves it in doubt. Follow leads, compute, challenge the briefing and stop when more work looks less useful.

Think through the forecast freely. Your colleagues will see the entire research conversation, including tool calls and results. Keep your own probabilities and intended answer for the separate forecast turn. Share relevant base rates, attributed forecasts and conditional results with their assumptions.

Write for colleagues who will decide independently. Explain what matters, including the strongest contrary evidence you found. Make corrections easy to spot. Show decisive numbers and their dates and units here or in the visible transcript. Your colleagues can see sources there but cannot open your files. Use ordinary prose, tables and links as useful.

The first reply can combine a private estimate and research calls. A complete estimate survives even when generation cuts off later in the turn. Research can proceed when a forecast is missing or invalid. tests/test_research_session.py covers these cases and interrupted tool batches.
<!-- SECTION:NOTES:END -->
