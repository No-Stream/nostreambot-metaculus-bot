---
id: TASK-79.6
title: Give every forecaster the entire visible research conversation in order
status: Done
assignee: []
created_date: '2026-12-12 05:31'
updated_date: '2026-12-12 06:11'
labels:
  - research
  - mantic
dependencies:
  - TASK-79.5
parent_task_id: TASK-79
priority: high
type: task
ordinal: 101000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Freeze the shared session immediately before asking for any final forecast. The researcher continues the original conversation with its workspace. Other members get the initial briefing and the complete visible research conversation through the final answer, once and in order, followed by their own forecast request. Each model has a million-token context window per the operator. No peer-specific selection, ranking, compression, image cap, pinning or truncation. The original preview shown by a tool is the shared result. Do not append every byte on disk.

Review research/agentic/peer_transcript.py, image_messages.py, loop.py:462, research/agentic_gap_fill.py:264, research/gap_fill_stages.py:155 and forecaster.py:1008. Retire task 69's selective image forwarding for this design. Keep every research image the researcher actually sees. Preserve role and source boundaries so external text remains data. Keep internal thoughts and all later forecast turns out of peers' inputs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At each member's actual request boundary, verify the briefing, messages, tool arguments, all results and images, failures, repeated attempts, corrections and final answer are present once per actual occurrence, in order. A table survives six later failed searches.
- [x] #2 An attributed probability and an accidental personal estimate in visible research both pass unchanged. Neither a forecast-like string nor missing provenance triggers filtering. No later member forecast or private continuation calculation leaks into the shared conversation.
- [x] #3 On timeout the panel gets all visible work to that point and an interruption notice. Only the public briefing and a finished report belong in the public research section. No raw transcript, hidden thoughts or unfinished draft appears there.
- [x] #4 Both platforms preserve existing forecast formatting, independent fan-out, continuation fallback, close-time protection and public size limits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The actual requests in test_continuation_pipeline_e2e cover six question formats, initial files, corrections and image delivery. test_research_session keeps the full record through six failed calls and an incomplete last reply. Peer inputs freeze before the continuing member forecasts.
<!-- SECTION:NOTES:END -->
