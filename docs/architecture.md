# Architecture

This document describes the current version-1 application contracts. It does not describe
a deployment or an evaluation-execution architecture.

## Layer ownership

### Gradio presentation

`app/gradio_app.py` is the small compatibility launcher for `app/ui/app.py`, the sole
default public application composition. The presentation package assembles a three-step
workspace from compact JSON-safe state, bilingual copy, appearance variables, paper discovery
contracts, review authority, generation runtime, and safe public result projections.
Presentation callbacks may emit explicit Search, Generate, Reset, export, and navigation
intents, but they do not:

- parse command-line stdout;
- construct an Anthropic SDK client directly;
- call FAISS directly;
- persist provider clients, index handles, source loaders, secrets, or local paths in the
  portable workspace.

The app is passive on import and construction. Locale/appearance changes, pane navigation,
basket editing, refresh/reload, and result rendering perform no operational work. Search is
metadata-only and explicit; generation is the sole public action that may enter hidden corpus,
index, retrieval, and provider orchestration.

Portable Gradio state contains only versioned JSON-safe locale, appearance, pane, source,
search-summary, basket, configuration, and result-reference data. Runtime search and result
objects remain in process-local identity registries. The former Streamlit presentation adapter,
its tests, and its runtime dependency have been retired; no fallback public workspace remains.

### Public application contracts

The public presentation depends on four UI-neutral application modules:

- `app/paper_discovery.py` executes explicit metadata search and resolves the ordered
  multi-query basket from process-local retained search authority.
- `app/review_authority.py` validates the exact selected papers, main topic, and canonical
  dimensions and derives one deterministic generation authority.
- `app/review_runtime.py` owns exactly-once generation intent handling and process-local
  result authority.
- `app/public_matrix.py` and `app/public_workspace_result.py` project the accepted canonical
  workspace into a user-facing Literature Matrix, Related Work draft, references, and six
  deterministic exports without copying internal run, chunk, model, or retrieval fields.

The Gradio layer calls these modules rather than reconstructing backend objects inside widget
callbacks. The generation service remains the only boundary that may download or parse PDFs,
build or reuse an index, retrieve evidence, or call the configured model provider.

### Application services

`src/application/` owns the UI-neutral contracts:

- `models.py` defines corpus, request, run, and portable workspace version-1 models.
- `discovery.py` normalizes versioned arXiv metadata behind an injected search boundary.
- `corpus_preparation.py` owns exact plans, staging, finalization, and accepted index reuse.
- `index_manifest.py` defines deterministic index identity and compatibility inputs.
- `index_service.py` inspects, builds, and reuses generation-scoped local indexes.
- `orchestrator.py` runs one dimension or all five through one service path.
- `provenance.py` validates retrieval snapshots and derives evidence records.

The service vertical is usable without importing Gradio. Source code under `src/` has
no dependency on `app/`.

### Output contracts

`src/output/` consumes detached, validated application records:

- `matrix_builder.py` creates the paper × canonical-dimension matrix.
- `exporter.py` validates and assembles the version-1 workspace export.
- `json_export.py` provides canonical JSON bytes, strict loading, and atomic persistence.
- `markdown_export.py` derives deterministic version-1 Markdown.
- `citation_export.py` derives bounded citation text and truthful `@misc` BibTeX.
- `literature_review.py` derives the version-1 human-verification review draft.
- `latex_export.py` derives bounded deterministic LaTeX from the validated review result.

JSON is canonical. Markdown, review, citation text, BibTeX, and LaTeX are derived views and
cannot add facts that are absent from the canonical workspace.

## Topic corpus authority

Topic mode uses two distinct authority boundaries:

1. explicit metadata search, followed by explicit paper selection;
2. exact corpus-plan preparation, followed by separate exact-plan confirmation.

Preparation inspects PDFs through the validated cache boundary, then freezes search
identity, selected versioned paper IDs and order, safe metadata, parser/chunker
configuration, exact cache/download actions, and current readiness identity. A cache
change invalidates unconsumed plan authority. Confirmed acquisition reports observed
cache reuse versus download and streams bounded per-paper progress while continuing
across individual paper failures. It requires at least two usable papers, validates a
staged manifest/chunk set, and finalizes atomically. Only a finalized corpus with a
compatible index can become active.

Runtime paths and service handles remain outside portable workspace state. Reset forgets
application-owned runtime selections and handles without deleting finalized corpora.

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

Internal application services use a two-step authority boundary:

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

Historical completed runs remain portable session history. Active evidence selectors,
matrix candidates and inputs, outcome references, and exports admit only runs whose
corpus and index identities both equal the active workspace identities.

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
| Literature-review draft | 1 |

No version-2 contract is implemented.

## Deferred boundaries

The current architecture does not provide authentication, public uploads, arbitrary public
ingestion, cloud infrastructure, production concurrency, deployment, benchmark execution, DOI
enrichment, venue inference, page mapping, CSV, PDF, DOCX, or presentation export. Those
omissions must not be filled implicitly by a passive application action.
