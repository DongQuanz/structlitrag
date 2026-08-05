# Architecture

StructLitRAG separates presentation, application coordination, source preparation, retrieval, generation, and output rendering. The public Gradio application uses one explicit topic-to-review workflow.

## Component boundaries

### Gradio presentation

`app/ui/` owns visible controls, the three workflow panes, navigation, progress presentation, language and appearance controls, result views, and downloads. UI callbacks convert user actions into application-service requests; they do not directly operate on document parsers, retrieval indexes, or model clients.

The public flow is:

```text
Find papers -> Configure review -> Results
```

Startup constructs the UI and service policies lazily. Operational work starts only after an explicit Search or Generate intent.

### Application services

Application services own:

- arXiv paper discovery and exact source-version authority;
- paper selection and review configuration;
- corpus readiness and index compatibility;
- explicit execution authority and duplicate-run prevention;
- progress and result-state transitions;
- validated workspace persistence and public result projection.

The `ReviewGenerationService` receives a canonical request and creates one exact selection authority before corpus preparation.

### Ingestion and indexing

Ingestion validates selected document identities, downloads or reuses cached PDFs, parses and chunks content, and finalizes a corpus atomically. Indexing uses FAISS with the configured `sentence-transformers/all-MiniLM-L6-v2` embedding contract, normalized 384-dimensional vectors, and an `IndexFlatIP` index. A generation is reused only when corpus identity, chunk identity, embedding configuration, vector dimension, index type, and metadata schema are compatible.

Local corpus, chunk, cache, and index files are runtime data. They are not portable UI state and are excluded from the public repository artifact boundary.

### Retrieval and synthesis

Retrieval builds a dimension-specific query and returns bounded evidence references. Per-paper extraction uses the selected paper's evidence set; cross-paper synthesis consumes the resulting per-paper summaries. Keeping these stages separate prevents corpus-level prose from being used as a Literature Matrix cell.

Interactive generation uses a bounded Anthropic client policy and a bounded repair attempt. Model and prompt configuration is recorded with each analysis run so a result can be inspected in context.

### Output

Output modules validate detached workspace records and produce deterministic JSON, Markdown, LaTeX, citation, BibTeX, and CSV representations. The canonical workspace is the source of truth for derived views. Public presentation receives sanitized projections rather than live provider responses, runtime clients, local paths, or raw exceptions.

## Data flow

```text
explicit arXiv search
        |
        v
retained metadata and exact paper selection
        |
        v
validated corpus and chunks
        |
        v
compatible retrieval index
        |
        v
dimension-specific evidence references
        |
        v
per-paper extraction records
        |
        v
cross-paper synthesis records
        |
        v
validated workspace
        |
        v
Literature Matrix, Related Work, and exports
```

## State model

Portable Gradio state stores only JSON-safe controls, exact identities, search summaries, configuration, and sanitized result state. Full catalogs, retained search results, source adapters, index handles, model clients, document text, and local filesystem locations remain in process-local or runtime storage.

Changing the basket, topic, dimensions, or retained search authority invalidates stale result authority. Ordinary rerenders, language changes, appearance changes, and step navigation preserve valid state and remain passive.

The workspace export is versioned plain data. Runtime clients, index handles, local filesystem locations, document text, raw model traffic, and unsanitized failures remain outside portable state.

## State and result truthfulness

A matrix cell has an explicit state rather than an invented answer. Supported cell states include:

- `not_run`;
- `unavailable`;
- `evidence`;
- `structural_error`.

Run-level outcomes can distinguish successful, partial, degraded, and failed work. Earlier completed dimensions remain available when a later dimension fails. The workspace reports a partial or degraded outcome instead of presenting incomplete work as complete.

## Evidence boundary

Evidence references retain paper identity, source-chunk identity, retrieval reference, ranking value, and an optional character offset. They establish which evidence set was used. They do not establish page mapping, factual confidence, DOI resolution, or sentence-level proof.

## Dependency direction

- `app/` may depend on application contracts under `src/`.
- source modules under `src/` do not depend on the Gradio layer.
- output renderers consume validated records rather than live runtime objects.
- passive startup does not perform paper discovery, document acquisition, indexing, retrieval, or generation.

## Deferred capabilities

The current architecture does not provide authentication, arbitrary public uploads, cloud hosting, page-level source mapping, DOI enrichment, automatic methodological screening, or a claim-entailment graph. These capabilities must be implemented explicitly rather than inferred from existing components.
