# Architecture

StructLitRAG separates presentation, application coordination, retrieval, generation, and output rendering. The boundary is designed so passive interface actions cannot accidentally start expensive or state-changing work.

## Component boundaries

### Gradio presentation

The UI owns visible controls, navigation, progress presentation, and downloads. UI callbacks convert user actions into application-service requests; they do not directly operate on document parsers, retrieval indexes, or model clients.

### Application services

Application services own:

- paper selection and review configuration;
- corpus readiness and index compatibility;
- explicit execution authority;
- duplicate-run prevention;
- progress and result-state transitions;
- validated workspace persistence.

### Ingestion and indexing

Ingestion validates selected document identities, stages parsing and chunk creation, and finalizes a corpus atomically. Indexing either reuses a compatible generation or creates a new generation after an explicit action.

Compatibility includes corpus identity, chunk identity, embedding configuration, vector dimension, index type, and metadata schema.

### Retrieval and synthesis

Retrieval builds a dimension-specific query and returns bounded evidence references. Per-paper extraction is kept separate from cross-paper synthesis so the Literature Matrix cannot be populated by corpus-level prose.

### Output

Output modules validate detached workspace records and produce deterministic JSON, Markdown, LaTeX, citation, BibTeX, and CSV representations.

## Data flow

```text
paper metadata and explicit selection
        ↓
validated corpus and chunks
        ↓
compatible retrieval index
        ↓
dimension-specific evidence references
        ↓
per-paper extraction records
        ↓
cross-paper synthesis records
        ↓
validated workspace
        ↓
Literature Matrix and exports
```

## State model

The portable workspace contains versioned plain data only. Runtime clients, index handles, local filesystem locations, document text, and unsanitized failures remain outside portable state.

Changing the basket or review configuration invalidates stale result authority. Ordinary rerenders, language changes, appearance changes, and step navigation preserve valid state and remain passive.

## Result truthfulness

A matrix cell has an explicit state rather than an invented answer. Supported states include:

- `not_run`
- `unavailable`
- `evidence`
- `structural_error`

Earlier completed dimensions remain available when a later dimension fails. The workspace reports a partial outcome instead of presenting incomplete work as complete.

## Evidence boundary

Evidence references retain paper identity, source-chunk identity, retrieval reference, ranking value, and an optional character offset. They establish which evidence set was used. They do not establish page mapping, factual confidence, or sentence-level proof.

## Dependency direction

- `app/` may depend on application contracts under `src/`.
- source modules under `src/` do not depend on the Gradio layer.
- output renderers consume validated records rather than live runtime objects.
- passive startup does not perform paper discovery, document acquisition, indexing, retrieval, or generation.

## Deferred capabilities

The current architecture does not provide authentication, arbitrary public uploads, cloud hosting, page-level source mapping, or automatic methodological screening. These capabilities must be implemented explicitly rather than inferred from existing components.
