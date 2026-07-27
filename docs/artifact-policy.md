# Artifact and security policy

StructLitRAG tracks only small, sanitized, reproducible evidence. Generated corpora,
downloaded papers, indexes, caches, raw model output, secrets, and private runtime
diagnostics stay outside Git.

## CI gate

Pull requests run Ruff, the complete pytest suite, and:

```text
python scripts/check_artifacts.py
```

The scanner uses only the Python standard library. It scans the approved roots that
currently exist and fails closed when an explicitly requested path is outside them.

## Allowlist

The approved tracked artifact roots are:

- `artifacts/` for future sanitized evidence and manifests;
- `tests/fixtures/application/` for versioned application/export fixtures.

Only UTF-8 text files with these suffixes are allowed:

```text
.csv .json .jsonl .md .toml .tsv .txt .yaml .yml
```

Each tracked artifact is limited to 1,000,000 bytes. Symbolic links and unrecognized or
binary file types are rejected.

The PDFs under `tests/fixtures/` are existing ingestion parser fixtures, not application
exports or release artifacts. They are deliberately outside the scanner's default roots.
No generated or downloaded PDF is approved for artifact tracking.

## Denylist

The scanner rejects:

- credential-shaped fields and values, including API keys, passwords, tokens, private
  keys, and common provider token formats;
- absolute user-home paths on Linux, macOS, or Windows;
- raw exception fields, stack traces, and traceback text;
- PDFs, including renamed files detected by their content header;
- FAISS/index, model-weight, NumPy, pickle, and other binary artifact formats;
- cache and index directories;
- oversized, invalid JSON, non-UTF-8, or unreadable files.

Serialized failures may retain stable fields such as `error_type`, `error_code`,
`fallback_reason`, and bounded warnings. They must not contain raw `error`, `exception`,
`traceback`, `stack`, or `error_message` values.

The scanner reports only the path, rule, and a sanitized explanation. It never echoes the
matched credential, local path, or raw error.

## Local and release boundaries

Ordinary PR tests mock arXiv, embedding/model, and Anthropic boundaries. They require no
API key, make no paid calls, and must not download model assets or build a production
index. Dependency installation is the documented
`python -m pip install -r requirements-dev.txt` setup step.

A clean-cache smoke test is separate release work for Sprint 4. It must validate
acquisition and rebuild instructions from an empty approved cache, with explicit rights,
network, model-asset, and spend authorization. A green PR suite does not claim that
clean-cache or release guarantee.
