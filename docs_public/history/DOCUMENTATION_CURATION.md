# Public documentation curation history

## Purpose

The internal learning archive was designed for chronological reconstruction, not public reading. This curation stage created a smaller external
documentation set without publishing the original `docs/` directory.

## Source audit

Source baseline: Git commit `6ff1e8c02a867d988b8f876113593171d2a2f1ad`.

- Internal documents: 171 files
- Internal history entries: 168
- Approximate size: 27,276 Markdown lines / 1.5MB
- Main history: 133 entries
- Optional history: 35 entries
- Terminal/code blocks: hundreds across implementation notes

A pattern scan found no actual access token, private key, email address or personal absolute home path. The main publication risk was excessive
operational detail, stale intermediate state and poor external navigation rather than a discovered credential.

## Curation decisions

1. Do not copy 168 history files into the public tree.
2. Rewrite the research narrative from verified closeout, result and architecture sources.
3. Preserve negative findings and important correction lessons.
4. Remove raw rows, task IDs, prompts, outputs, traces and local filesystem details.
5. Keep commit hashes and repository-relative evidence links where they support provenance.
6. Separate Main milestones from Optional extensions.
7. Treat unexecuted extensions as limitations, not unfinished Main work.

## Output structure

- Seven topic documents plus a public index
- Main milestone timeline
- Optional extension summary
- Failure/correction summary
- This curation record

## Validation performed

- All local Markdown links resolve.
- Required representative metrics appear in the public result document.
- No personal absolute path was found.
- No GitHub/OpenAI/Hugging Face token-like value was found.
- No email or private-key block was found.
- No raw selected task ID was included.
- No unresolved placeholder status remains.
- Only paths under `docs_public/` are eligible for staging in this publication commit.

## Publication boundary

The internal `docs/` directory remains ignored and local-only. Future public documentation changes should edit `docs_public/` directly or repeat
the curation process; they should not bulk-copy internal history.
