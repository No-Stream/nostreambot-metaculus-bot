---
id: TASK-87
title: Keep auxiliary requests and rejected pages out of research inputs
status: Done
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 19:40'
labels:
  - research
  - cost
dependencies: []
priority: high
type: bug
ordinal: 115000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/orchestrator.py:156 binds the workspace before providers run. fetch_ladder/classify.py:816 publishes direct HTTP 200 bodies before classification. The auxiliary contexts in fetch_ladder/rungs.py:703,778,1004 and the direct robots check in agentic/tools.py:784 inherit it. agentic/loop.py:415 excludes cached images but cannot undo an existing download. The inventory goes to both the researcher and peers.

Use request purpose to distinguish internal requests from requested sources. Stage bytes with the existing streaming limits and commit eligible inputs only once their role is known. Exclude internal robots and auxiliary traffic, recognized throttle pages and intermediate refresh stubs. Keep requested sources when extraction alone fails, including large or unknown files. Preserve separate delivery of resolution images and explicit image access. Check cache materialization and redirect aliases for a second route into inventory.

An offline robots check saved robots.txt in the active workspace. fetch_ladder/context.py:234 resets only rung and capture lists. The record argument in agentic/tools.py:213 controls logging. Keep the decision to save a source independent of logging, and distinguish a directly requested feed or image from one fetched internally.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Drive both robots checks, derived feed and archive lookups with fake responses. Internal fetches still serve their caller and respect transport limits without creating inputs, charging retained bytes or leaking paths to either transcript.
- [x] #2 Follow a refresh to a real file and exercise an HTTP 200 throttle. Only the eligible final file survives. Verify byte accounting, aliases, normal escalation, cleanup on interruption and provider image handling through the orchestrator.
- [x] #3 Retain complete requested data even if unreadable locally. Preserve the workspace download limits, the smaller preview caps and the terminal local refusal for oversized previews.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Direct requests stage bytes until classification. Auxiliary traffic, rejected interstitials, refresh hops and provider images stay out of the inventory. A rendered result releases aliases to the unreadable shell while keeping the downloaded bytes. tests/test_workspace_download.py exercises internal and public routes, refresh aliases and quota recovery.
<!-- SECTION:FINAL_SUMMARY:END -->
