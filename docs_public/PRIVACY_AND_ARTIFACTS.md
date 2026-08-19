# Privacy and artifact policy

## 1. Why public evidence is aggregate-only

The project processes dataset instructions, generated outputs, hidden representations, per-row probabilities and tool results. These values are
useful for local verification but unnecessary for a public portfolio review.

Public evidence therefore records provenance and aggregates rather than raw rows.

## 2. Tracked versus local-only

### Tracked

- Contracts and fixed configs
- Dataset/model revision and file hashes
- Aggregate counts, rates and confusion matrices
- Runtime identity and boundary flags
- Deterministic Markdown reports
- Failure evidence without raw row content

### Local-only

- Raw dataset files and cache
- Downloaded model weights
- Hidden-state tensors and checkpoints where excluded
- Per-row IDs, predictions and probabilities
- Raw prompts and model outputs
- Individual Agent traces and tool results
- Attempt markers containing local execution state

## 3. Agent trace policy

Individual traces may contain:

- Query
- Task and trace identifiers
- Route probability
- Tool name, latency and result
- Verifier/fallback status
- Token counts

They are stored in a private ignored root with directory mode `0700` and file mode `0600`. The validator rejects duplicate keys, NaN/Infinity,
unknown fields and credential-like object keys. Public evidence contains trace counts and hashes, not trace bodies or identifiers.

## 4. Public documentation sanitization

`docs_public/` intentionally excludes:

- Local absolute filesystem paths
- Credentials, session identifiers and private endpoints
- Raw task instructions and answer text
- Generated model output
- Per-row probabilities or hidden values
- Full terminal logs and tracebacks
- Inode, mtime and local candidate filenames
- Internal working agreements and agent-operation instructions

Commit hashes and repository-relative paths may be retained because they support public provenance.

## 5. Source licensing

Dataset, model, paper and benchmark sources retain their original licenses and notices. This repository does not redistribute downloaded model
weights or raw benchmark content merely because their metadata and hashes are public.

Relevant tracked notices:

- [Qwen model notice](../models/notices/QWEN3_1_7B.md)
- [When2Tool dataset notice](../data/notices/WHEN2TOOL_DATASET.md)

## 6. Pre-push checks

Only this directory should be staged for a public-documentation commit.

```bash
git add docs_public/
git diff --cached --name-only
```

Every staged path must begin with `docs_public/`. A public release should also scan for secret-like strings, absolute user paths and broken local
links.
