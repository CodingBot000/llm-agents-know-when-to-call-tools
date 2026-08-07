# When2Tool dataset provenance notice

- Source repository: https://huggingface.co/datasets/cesun/When2Tool
- Pinned revision: `4a6d05f2ac8fc366c9fe5760c395ebe0f0320537`
- Pinned card: https://huggingface.co/datasets/cesun/When2Tool/blob/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537/README.md
- Declared dataset license in the pinned card: `mit`
- Related paper: “LLM Agents Already Know When to Call Tools -- Even Without Reasoning,” arXiv:2605.09252

The pinned repository tree does not contain a standalone `LICENSE`, `NOTICE`,
`COPYRIGHT`, or equivalent file. The pinned card also does not contain a
complete MIT permission text or an explicit copyright notice.

This project therefore does not track or redistribute the upstream Parquet
file or selected upstream rows. Those files remain under ignored local
`data/cache/` and `data/processed/` paths. The tracked manifest contains only
provenance metadata, task IDs, and cryptographic hashes.

Do not infer that the dataset card's license applies to the separate When2Tool
source-code repository. Before redistributing upstream rows, re-check the
upstream license and notice information and preserve any authoritative notice
that becomes available.

The pinned card's loading example names `Trustworthy-ML-Lab/When2Tool`, but the
fixed revision used here resolves under `cesun/When2Tool`. The adapter asserts
the latter repository ID and full revision.
