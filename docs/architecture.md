# Architecture

This document describes the current version-1 application contracts. It does not describe
a deployment or an evaluation-execution architecture.

## Layer ownership

### Streamlit presentation

`app/streamlit_app.py` is the application entry point. Components under
`app/components/` render and restore portable workspace state. Presentation code may
request an application action, but it does not:

- parse command-line stdout;
- construct an Anthropic SDK client directly;
- call FAISS directly;
- persist provider clients, index handles, source loaders, secrets, or local paths in the
  portable workspace.

The app is passive on import and rerun. Corpus inspection, index mutation, analysis, and
source loading each require a deliberate action.

### Application services

`src/application/` owns the UI-neutral contracts:

- `models.py` defines corpus, request, run, and portable workspace version-1 models.
- `index_manifest.py` defines deterministic index identity and compatibility inputs.
- `index_service.py` inspects, builds, and reuses generation-scoped local indexes.
- `orchestrator.py` runs one dimension or all five through one service path.
- `provenance.py` validates retrieval snapshots and derives evidence records.

The service vertical is usable without importing Streamlit. Source code under `src/` has
no dependency on `app/`.

### Output contracts

`src/output/` consumes detached, validated application records:

- `matrix_builder.py` creates the paper × canonical-dimension matrix.
- `exporter.py` validates and assembles the version-1 workspace export.
- `json_export.py` provides canonical JSON bytes, strict loading, and atomic persistence.
- `markdown_export.py` derives deterministic version-1 Markdown.
- `citation_export.py` derives bounded citation text and truthful `@misc` BibTeX.

JSON is canonical. Markdown, citation text, and BibTeX are derived views and cannot add
facts that are absent from the canonical workspace.

## Corpus and index lifecycle

Readiness starts from three fixed/local inputs: a corpus manifest, its chunk records, and
an index root. Inspection validates identities and artifacts before exposing an analysis
handle.

```text
missing corpus/chunks
        -> truthful not-ready state

valid corpus + compatible index manifest/artifacts
        -> reuse existing generation

valid corpus + missing/stale/corrupt index
        -> truthful action required
        -> build/rebuild only after explicit action
```

Compatibility is manifest-based. It includes corpus and chunk identities plus embedding,
normalization, vector-dimension, index-type, and metadata-schema configuration. A
compatible index is reused; a passive rerun never mutates it.

## Analysis authority

The UI uses a two-step authority boundary:

1. `prepare_analysis_plan` validates readiness and computes exact request/logical-run
   identities, canonical scope, duplicate information, and conservative call bounds.
2. `execute_prepared_plan` revalidates the exact plan and delegates to the shared
   `analyze` or `analyze_all` service.

Preparation does not execute provider calls. Confirmation is exact-plan authority, not
blanket provider authority. Run reservation and duplicate guards reject repeated logical
work before the pipeline. A completed rerun requires a one-shot authorization for its
exact logical key.

All-five execution uses the canonical order:

1. `Problem`
2. `Method`
3. `Dataset`
4. `Results`
5. `Limitations`

Each completed `AnalysisRun` is validated and persisted independently. If a later
dimension fails, the earlier safe prefix remains available and the workspace reports a
partial outcome. A first-dimension failure reports failed.

## Evidence and provenance

A retrieval snapshot retains:

- canonical paper ID;
- exact retrieval reference;
- exact source chunk ID;
- retrieval score;
- stored character offset, which may be null;
- a non-content text reference.

Per-paper evidence records retain usable/unavailable evidence, extraction state,
generation/fallback state, provenance availability, and citation identity. Exact source
text is loaded only by the explicit source action and remains runtime state.

The retrieval score is not a claim-support, confidence, factuality, or entailment score.
A character offset is not a page number. The application makes no sentence-level
entailment or page-mapping claim.

## Matrix and synthesis separation

The matrix is deterministic and complete for every canonical paper × canonical
dimension. A cell is derived only from the selected run's per-paper extraction record.
Its state is one of:

- `not_run`
- `unavailable`
- `evidence`
- `structural_error`

Cross-paper synthesis belongs to run detail and synthesis sections. It never populates a
matrix cell.

## Portable trust boundary

Persistent, session, cached, and exported portable state is limited to versioned plain
data. Runtime handles stay outside it. Validation rejects nonportable or sensitive fields,
including clients, index objects, secrets, local paths, prompts, provider payloads, and
raw exceptions.

The artifact scanner independently enforces small UTF-8 allowlisted files and rejects
credential-shaped values, user-home paths, raw tracebacks, PDFs/binaries, caches, and
index artifacts.

## Contract versions

The application uses these contract versions:

| Contract | Version |
| --- | ---: |
| Corpus manifest | 1 |
| Index manifest | 1 |
| Analysis run | 1 |
| Workspace/canonical JSON | 1 |
| Literature matrix | 1 |
| Markdown | 1 |
| Citation export | 1 |

No version-2 contract is implemented.

## Deferred boundaries

The current architecture does not provide authentication, public uploads, arbitrary
public ingestion through Streamlit, cloud infrastructure, production concurrency,
deployment, benchmark execution, DOI enrichment, venue inference, page mapping, CSV, or
LaTeX export. Those omissions must not be filled implicitly by a passive application
action.
