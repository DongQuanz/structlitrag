# Artifact and security policy

StructLitRAG tracks only small, sanitized, reproducible files. Downloaded papers, generated corpora, indexes, caches, source text, model output, secret values, and local runtime diagnostics stay outside Git.

## Repository check

Run from the repository root:

```text
python scripts/check_artifacts.py
```

The scanner checks approved artifact roots and fails closed when an explicit path falls outside them. It is a repository hygiene check, not a guarantee that ignored runtime data is safe to share.

## Tracked data roles

Tracked data has one of these roles:

- `artifacts/` contains small sanitized receipts when a result is intentionally retained;
- `tests/fixtures/application/` contains versioned application fixtures;
- `tests/fixtures/exports/` contains canonical and derived export fixtures;
- `data/` contains only checked-in placeholders and safe small inputs. Runtime corpus, chunk, index, and cache paths are ignored.

The artifact scanner's approved roots are:

- `artifacts/`;
- `tests/fixtures/application/`;
- `tests/fixtures/exports/`.

## Allowed artifacts

Allowed artifacts are UTF-8 text with an approved suffix and a bounded size. Symbolic links, unsupported binary formats, invalid JSON, unknown suffixes, and oversized files are rejected.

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

Serialized failures may retain stable fields such as `error_type`, `error_code`, and bounded warnings. They must not retain raw exception messages, provider payloads, or local runtime details.

## Export fixtures

Export fixtures have separate roles:

- canonical JSON is the validated workspace artifact;
- Markdown and LaTeX are deterministic views of that workspace;
- citation text is a bounded reference view;
- BibTeX preserves supplied paper metadata without inventing publication facts.

Fixtures may contain synthetic metadata and short evidence summaries. They must not contain full source passages, secret values, runtime locations, raw model traffic, or raw downloaded corpus data.

## Local runtime boundary

Ordinary tests replace network-facing and model-facing boundaries with controlled fixtures. Generated PDFs, chunks, index generations, local model caches, synthesis outputs, and generated run records remain ignored runtime data. A successful artifact scan does not make ignored runtime data safe to commit.
