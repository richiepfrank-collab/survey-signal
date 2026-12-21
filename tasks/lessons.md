# Lessons

Project-specific lessons (see `GovernanceFile.md`, rule 3). Newest first.

- **2026-12-21 — Reproduce a UI bug before describing its trigger.** The evaluation
  said the confidence slider alone made `y`/`n`/`u` hit the wrong candidate. The
  list is sorted by confidence, so filtering only trims the end and cannot shift
  indices; the real trigger was a refresh after new detections arrived. Rule:
  write the failing browser test first, then state the trigger it proves.
