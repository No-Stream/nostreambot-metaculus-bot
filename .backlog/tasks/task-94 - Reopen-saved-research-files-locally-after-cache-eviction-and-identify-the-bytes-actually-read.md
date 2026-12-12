---
id: TASK-94
title: >-
  Reopen saved research files locally after cache eviction and identify the
  bytes actually read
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
ordinal: 122000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. TASK-79.2 requires reopening local data without another request. metaculus_bot/research/agentic/tools.py:638–665 recognizes archives and preview errors but falls through for ordinary saved files. After fetch_ladder/run_cache.py:748 evicts a read, fetch at tools.py:727 and _document_input at line 871 can request the URL again. If that request yields no text, read_document can claim a paid read. _attach_local_file at line 984 looks up the URL's latest file even when that file did not supply the answer.

Use the retained revision as the source for local reopening. Reuse existing bounded readers, selectors and digest logic. Keep navigation and local failure explicit when a preview cannot be built. Distinguish a true first remote read from an available saved file. Bind paths to the actual read result across redirects and concurrent revisions. Preserve platform blocks, legitimate fresh acquisition, original file access and the paid reader's zero-retrieval suppression.

Offline reproduction with a one-entry cache and a second artifact evicting data.csv left the file containing count 10. With the free ladder returning an error, the public read_document handler invoked the mocked ladder once and the mocked paid reader once, returned count 99 with status ok and attached ../inputs/1-data.csv. A separate fetch with a changed cache artifact also attached the old path. Neither experiment contacted a provider.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Using mocked transports, fetch a small CSV, force real cache eviction while keeping the workspace alive, then paginate and ask about it. Make a second response unavailable or different. Verify the original values and path, one HTTP request overall, zero paid calls and no allowance consumed.
- [x] #2 Exercise a redirected file, a workbook sheet, text and an unsupported or over-limit preview. Preserve local selection errors and byte limits. Verify two versions of one URL cannot silently exchange paths.
- [x] #3 A truly remote answer remains possible where allowed and never claims unrelated local bytes. Cover through public tool handlers and inspect what reaches continuation and peers.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Public tools reopen retained revisions and associate answers with the bytes that supplied them. tests/test_local_source_tools.py forces cache eviction, checks the unchanged paid allowance and tests a remote answer racing a new download. Workspace and image suites cover redirects, selections, unsupported files and saved pixels.
<!-- SECTION:FINAL_SUMMARY:END -->
