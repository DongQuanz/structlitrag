# Artifact and security policy

StructLitRAG tracks only small, sanitized, reproducible evidence. Generated corpora,
downloaded papers, indexes, caches, full source text, raw provider/model output, secrets,
and private runtime diagnostics stay outside Git.

## CI gate

Pull requests run pytest, Ruff, and:

```text
python scripts/check_artifacts.py
```

The scanner uses the Python standard library. With no arguments it scans every approved
root that currently exists. An explicitly requested path outside those roots fails
closed.

## Approved roots

The exact tracked artifact roots are:

- `artifacts/` for small sanitized evidence when present;
- `tests/fixtures/application/` for versioned application fixtures;
- `tests/fixtures/exports/` for canonical JSON and derived Markdown, citation, and BibTeX
  goldens.

Internal handoff and execution evidence is retained outside the public product repository.
It is not an approved public artifact root and is not required by product CI.

Only UTF-8 text files with these suffixes are allowed:

```text
.bib .csv .json .jsonl .md .toml .tsv .txt .yaml .yml
```

Each artifact is limited to 1,000,000 bytes. Symbolic links, unknown suffixes, binary
content, and invalid JSON are rejected.

The PDFs under `tests/fixtures/` are existing ingestion parser fixtures and lie outside
the approved artifact roots. No generated or downloaded PDF is approved for artifact
tracking.

## Rejected content

The scanner rejects:

- credential-shaped fields and values, including API keys, passwords, tokens, private
  keys, and common provider token formats;
- absolute user-home paths on Linux, macOS, and Windows;
- raw exception fields, stack traces, and traceback text;
- PDFs, including renamed files detected from their header;
- FAISS/index, model-weight, NumPy, pickle, and other binary formats;
- cache and index directories;
- oversized, invalid JSON, non-UTF-8, unreadable, or symbolic-link artifacts.

Serialized failures may retain stable fields such as `error_type`, `error_code`,
`fallback_reason`, and bounded warnings. They must not retain raw `error`, `exception`,
`traceback`, `stack`, or `error_message` values.

The scanner reports only the path, rule, and a sanitized explanation. It never echoes a
matched credential, local path, provider payload, source passage, or raw error.

## Export fixtures

The version-1 export fixtures have distinct authority:

- canonical JSON is the canonical workspace artifact;
- Markdown is deterministically derived from canonical JSON;
- citation text is a bounded identity view of the same workspace;
- BibTeX is a truthful `@misc` view of the same canonical papers.

Fixtures may contain sanitized synthetic metadata and evidence summaries. They must not
contain PDF/full-text content, prompts, provider request/response payloads, cache/index
artifacts, credentials, user-home paths, or raw errors.

## Local and release boundaries

Ordinary tests mock arXiv, embedding/model, retrieval-network, and provider boundaries.
They require no provider credential or live provider call and must not download
model/tokenizer assets, PDFs, or metadata.

Downloaded PDFs, topic-workspace corpora, generated chunks, index generations, local
tokenizer/model caches, and synthesis outputs remain ignored runtime data. Reset does not
delete these local corpora. The artifact scanner does not make ignored runtime data safe
to commit.

A clean-cache network smoke, benchmark, deployment, publication, release, or tag requires
separate internal authorization and review. A green offline suite does not claim any of
those outcomes.
