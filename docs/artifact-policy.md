# Artifact and security policy

StructLitRAG tracks only small, sanitized, reproducible files. Downloaded papers, generated corpora, indexes, caches, source text, model output, secret values, and local runtime diagnostics stay outside Git.

## Repository check

Run:

```text
python scripts/check_artifacts.py
```

The scanner checks approved artifact roots and fails closed when an explicit path falls outside them.

## Approved roots

The tracked artifact roots are:

- `artifacts/` for small sanitized evidence when present;
- `tests/fixtures/application/` for versioned application fixtures;
- `tests/fixtures/exports/` for canonical and derived export fixtures.

Allowed artifacts are UTF-8 text with an approved suffix and a bounded size. Symbolic links, unsupported binary formats, invalid JSON, and unknown suffixes are rejected.

## Rejected content

Tracked artifacts must not contain:

- secret-shaped names or values;
- authentication material or secret tokens;
- absolute user-home locations;
- raw exceptions, stack traces, or traceback text;
- full document text or downloaded documents;
- raw model requests or responses;
- generated indexes, model weights, caches, NumPy arrays, or pickle data;
- unreadable, non-UTF-8, oversized, or symbolic-link files.

Serialized failures may retain stable fields such as `error_type`, `error_code`, and bounded warnings. They must not retain raw exception messages or local runtime details.

## Export fixtures

Export fixtures have separate roles:

- canonical JSON is the validated workspace artifact;
- Markdown and LaTeX are deterministic views of that workspace;
- citation text is a bounded reference view;
- BibTeX preserves supplied paper metadata without inventing publication facts.

Fixtures may contain synthetic metadata and short evidence summaries. They must not contain full source passages, secret values, runtime locations, or raw model traffic.

## Local runtime boundary

Ordinary tests replace network-facing and model-facing boundaries with controlled fixtures. Generated PDFs, chunks, index generations, local model caches, and synthesis outputs remain ignored runtime data. A successful artifact scan does not make ignored runtime data safe to commit.
