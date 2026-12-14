---
id: TASK-88
title: Recognize downloaded ZIP archives by content without misrouting Office files
status: Done
assignee: []
created_date: '2026-12-12 18:20'
updated_date: '2026-12-12 19:40'
labels:
  - research
dependencies: []
priority: high
type: bug
ordinal: 116000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Research harness review, 2026-12-12. metaculus_bot/research/fetch_ladder/classify.py:828 short-circuits a .zip path before HTML classification. agentic/tools.py:645–652 separately trusts the suffix or application/zip. HTML at a .zip URL can therefore bypass throttle handling and rendering. A real archive from an extensionless export with a generic media type can miss lazy navigation or be refused above the preview cap.

Use a shared bounded content decision on initial download and reopen. Reuse source_documents.py:165–245 for signature and package semantics. A ZIP signature also identifies modern spreadsheets and Word documents. Preserve their specific readers and avoid inflating every member. Normalize MIME whitespace in workspace.py:54–56 and preserve usable suffixes when truncating names. A misleading filename must not decide the reader.

With mocked responses, a 200 HTML throttle page at /download.zip returned success with local_kind archive. A genuine ZIP stored as .bin with application/x-zip-compressed returned no workspace outcome on reopen.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise throttled HTML, a login page and a renderable shell at .zip URLs through real dispatch with mocked transports. They follow the ordinary HTML routes on first access and reopen.
- [x] #2 Test extensionless ZIPs served as application/x-zip-compressed and application/octet-stream below and above the preview cap. Inventory reads no member bodies. Selecting one member reads just that member without another request.
- [x] #3 Include XLSX and DOCX packages, a damaged archive, mixed-case or padded media types and long names. Preserve sheet selection, extraction limits and access to the original bytes.
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Container detection uses signatures and ZIP directory entries. tests/test_workspace_download.py covers both generic ZIP media types and sizes, selected-member reads, Office packages, damaged bytes, shell rendering, login and throttle pages. The original file remains available after a preview refusal.
<!-- SECTION:FINAL_SUMMARY:END -->
