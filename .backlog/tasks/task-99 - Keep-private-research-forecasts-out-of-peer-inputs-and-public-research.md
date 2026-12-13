---
id: TASK-99
title: Keep private research forecasts out of peer inputs and public research
status: Done
assignee: []
created_date: '2026-12-13 02:23'
updated_date: '2026-12-13 02:54'
labels:
  - research
dependencies: []
priority: high
ordinal: 127000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
P0 launch blocker. A saved research run included a personal forecast in the ordinary report, as prose and a complete JSON distribution. The renderer removed only private tool calls. Exercise the report and peer paths together, including interrupted conversations. Preserve private measurement and continuation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify offline with realistic model responses and actual peer and public boundaries.
- [x] #2 Retain private captures for measurement, never substitute raw research for withheld content.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The selected boundary supersedes TASK-79.6 on accidental disclosures. Preserve the full conversation and redact recognizable answers. The private channel and continuation stay separate. Offline replay preserved 740 legacy reports and 19,080 tool exchanges and withheld all 730 opening and 688 closing answers inserted as visible text. The single free-form replay kept all seven public tool exchanges. Arbitrary prose and images remain a risk. Of 639 selected lines judged personal answers, 150 remained unchanged. These stress examples come from forecast rationales and cannot estimate the research leak rate.
<!-- SECTION:NOTES:END -->
