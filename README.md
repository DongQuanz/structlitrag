<div align="center">

# StructLitRAG

**Dimension-Aware Retrieval-Augmented Generation for Traceable Academic Literature
Synthesis**

[Overview](#project-overview) · [Why StructLitRAG?](#why-structlitrag) ·
[Quickstart](#quickstart) · [Architecture](#architecture-overview) ·
[Documentation](#documentation)

</div>

---

## Project overview

StructLitRAG is a local-first research workspace for comparing an academic corpus across
five research dimensions:

`Problem` · `Method` · `Dataset` · `Results` · `Limitations`

Literature comparison is difficult when papers describe their questions, methods,
datasets, findings, and caveats in different places and at different levels of detail.
StructLitRAG organizes analysis around the same five dimensions for every paper, making
cross-paper comparison a first-class output rather than an afterthought.

The system combines dimension-aware retrieval, per-paper evidence extraction, cross-paper
synthesis, an evidence-derived literature matrix, and portable outputs while retaining
exact evidence references and explicit failure states.

The current application supports both an inspected fixed/local corpus and an explicit
local arXiv topic-to-review workflow. It is a local research application, not a public
hosted service or production deployment.

## Why StructLitRAG?

StructLitRAG is designed for structured, traceable comparison:

| Capability | What it provides |
| --- | --- |
| Five-dimension analysis | A consistent view of each paper's problem, method, dataset, results, and limitations |
| Shared analysis service | The same application path for one selected dimension or all five |
| Evidence traceability | Paper, retrieval, and source-chunk references retained with each result |
| Matrix/synthesis separation | Per-paper extraction in matrix cells; cross-paper synthesis in its own view |
| Truthful outcomes | Partial, degraded, failed, unavailable, and not-run states remain visible |
| Portable outputs | Canonical JSON plus derived Markdown, citation text, and BibTeX |
| Review draft | Deterministic evidence-derived draft, clearly marked for human verification |
| Passive reruns | No implicit analysis execution during ordinary application reruns |

## Core outputs

### 1. Literature Matrix

The Literature Matrix is a paper × dimension view with one cell for every paper and
research dimension. Each cell is built only from that paper's extraction record for the
selected run.

### 2. Dimension-Level Synthesis

Each analyzed dimension can include a cross-paper synthesis. It is displayed separately
from the matrix, so a corpus-level conclusion cannot be mistaken for per-paper evidence.

### 3. Evidence and Provenance

Retrieved evidence retains the paper ID, retrieval reference, source chunk ID, retrieval
score, and stored character offset when available. Source excerpts are loaded only
through a separate inspection action.

The retrieval score is not confidence or claim support. Traceability is chunk-level; it
does not establish sentence-level entailment or a PDF page number.

### 4. Portable Outputs

The output layer provides:

- canonical JSON workspace data;
- derived Markdown generated from that JSON;
- bounded citation rendering for the same papers;
- truthful `@misc` BibTeX with one key per paper.
- a deterministic literature-review draft with the five canonical sections and evidence
  matrix.

These renderers preserve supplied metadata. They do not infer DOI, venue, pages, or
publication status.

## Quickstart

Create a virtual environment and install the development requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

Start the application:

```bash
streamlit run app/streamlit_app.py
```

Startup is passive. It does not inspect a corpus, build an index, retrieve evidence, load
source excerpts, or execute provider calls. No provider credential is required to start
the app or inspect readiness.

The fixed/local workflow uses these default inputs:

- corpus manifest: `data/corpus_manifest.json`
- chunks: `data/chunks/chunks.json`
- index root: `data/index`

Generated corpora, PDFs, chunks, indexes, caches, and synthesis output are local runtime
data and must not be committed.

## Application workflow

For topic-to-review:

1. Choose **Topic to review**, enter a topic and bounded result limit, then explicitly
   search arXiv metadata.
2. Select papers, prepare the exact corpus plan (including validated local PDF cache
   reuse), inspect it, and confirm it separately.
3. Follow visible per-paper acquisition/parsing/chunking progress and final states.
4. Explicitly build or reuse the compatible index and activate the finalized corpus.
5. Prepare and confirm one-dimension or all-five analysis.
6. Inspect evidence, synthesis, matrix, and the generated review draft.
7. Explicitly prepare downloads for canonical JSON, workspace Markdown, review Markdown,
   citation text, and BibTeX.

Completed run history is retained across corpus and index changes, but active selectors,
matrices, outcomes, and exports use only runs matching both active identities exactly.

For an existing fixed/local corpus:

1. Choose **Fixed/local corpus**, then **Load and inspect fixed/local corpus**.
2. Review the corpus and index compatibility result.
3. Reuse a compatible index, or choose the available build/rebuild action when required.
4. Enter the research topic.
5. Choose one dimension or all five.
6. Prepare the exact analysis plan.
7. Separately confirm execution.
8. Inspect outcomes, evidence, provenance, synthesis, and the Literature Matrix.
9. Load source excerpts explicitly when deeper inspection is required, then prepare
   review/export files when desired.

Preparation shows the exact planned work without executing provider calls. Execution
requires a separate confirmation.

A compatible index is reused without rebuilding. Missing, stale, and corrupt index states
remain visible and require a deliberate build or rebuild action. Earlier completed
dimensions remain available if a later dimension fails.

For result-state details and recovery behavior, see
[Application usage](docs/application-usage.md).

## Architecture overview

The application follows one UI-neutral analysis path from inspected local data to
traceable outputs:

```text
topic + explicit metadata search + paper selection
        ↓
exact corpus plan + separate confirmation
        ↓
staged PDF validation/parsing/chunking
        ↓
finalized corpus
        ↓
        ├─────────────── fixed/local corpus
        ↓
explicit corpus and index inspection
        ↓
compatible index reuse or explicit rebuild
        ↓
prepare exact one-dimension or all-five plan
        ↓
separate execution confirmation
        ↓
dimension-aware retrieval
        ↓
per-paper evidence extraction
        ↓
cross-paper synthesis
        ↓
literature matrix + canonical JSON
        ↓
derived workspace Markdown + review draft + citations + BibTeX
```

Layer ownership stays deliberately clear:

| Layer | Responsibility |
| --- | --- |
| Streamlit presentation | Readiness, analysis controls, state-aware results, evidence inspection, and matrix views |
| Application services | Corpus/index lifecycle, requests, run persistence, progress, duplicate guards, and provenance |
| Retrieval and synthesis | Dimension-aware retrieval, per-paper extraction, and cross-paper synthesis boundaries |
| Output | Matrix assembly, JSON validation/persistence, Markdown, review draft, citation text, and BibTeX |

Streamlit does not parse command-line output and does not call provider SDKs or FAISS
directly. Source modules under `src/` do not depend on `app/`. Output renderers consume
validated, detached workspace records.

See [Architecture](docs/architecture.md) for the detailed dependency and trust
boundaries.

## Project structure

The maintained repository is organized around the application, service, and output
layers:

```text
StructLitRAG/
├── app/
│   ├── streamlit_app.py
│   ├── analysis.py
│   ├── readiness.py
│   └── components/
├── src/
│   ├── application/
│   ├── ingestion/
│   ├── indexing/
│   ├── retrieval/
│   ├── synthesis/
│   └── output/
├── docs/
├── tests/
└── scripts/
    └── check_artifacts.py
```

Network-facing ingestion utilities are wrapped by explicit application-service actions.
Passive startup and reruns never search or download papers.

## Export and traceability guarantees

JSON is the canonical portable workspace. Workspace Markdown, literature-review draft,
citation text, and BibTeX are derived views of validated JSON workspace records.

The output rules are intentionally simple:

- matrix cells contain per-paper extraction summaries only;
- final cross-paper synthesis remains separate from matrix cells;
- one BibTeX key maps to one paper;
- missing publication metadata is omitted rather than invented;
- unavailable evidence remains unavailable instead of appearing successful.

Current public format versions are:

| Format | Version |
| --- | ---: |
| Corpus manifest | 1 |
| Index manifest | 1 |
| Workspace JSON | 1 |
| Literature Matrix | 1 |
| Markdown | 1 |
| Citation export | 1 |
| Literature-review draft | 1 |

Detailed output behavior is documented in
[Application usage](docs/application-usage.md) and
[Architecture](docs/architecture.md).

## Development and validation

Run the repository validation commands:

```bash
pytest -q
ruff check .
ruff format --check .
python scripts/check_artifacts.py
```

Authoritative tests run offline using existing local assets and mocked external
boundaries. They must not download tokenizers, embeddings, models, PDFs, or metadata.
Continuous integration runs pytest, Ruff lint, Ruff formatting, and the artifact scan.

## Security and artifact policy

Provider credentials are supplied through the configured process environment. Credential
values must never enter source, portable workspace state, exports, logs, or tracked
artifacts.

Generated PDFs, full source text, model or provider payloads, caches, index binaries, raw
errors, prompts, and user-home paths are not tracked. Passive startup, readiness
inspection, and plan preparation do not execute provider calls.

See [Artifact and security policy](docs/artifact-policy.md) for approved artifact roots,
content restrictions, and scanner behavior.

## Current limitations

- Topic discovery is limited to explicit arXiv metadata search; there is no arbitrary
  upload, non-arXiv search, or automatic screening.
- Analysis preparation and confirmation are less discoverable when the sidebar is
  collapsed.
- Source traceability is chunk-level, not sentence- or page-level verification.
- Scanned or low-text PDFs do not have an OCR fallback.
- DOI and venue enrichment are not implemented.
- IEEE, APA, MLA, CSV, and LaTeX output are not implemented.
- The generated review is a draft requiring human verification, not a systematic review
  or a manuscript ready for submission.
- Authentication, public deployment, and production concurrency are not provided, and no
  production-readiness claim is made.
- No benchmark execution or formal evaluation result is presented.

## Documentation

- [Application usage](docs/application-usage.md) — local workflow, state meanings,
  evidence inspection, and recovery.
- [Architecture](docs/architecture.md) — layer ownership, analysis flow, and trust
  boundaries.
- [Artifact and security policy](docs/artifact-policy.md) — tracked-artifact allowlists
  and privacy rules.

## Ingestion utilities

The repository includes separate command-line utilities for arXiv search and PDF
download:

```bash
python src/ingestion/arxiv_search.py --query "vision transformer" --n 5 --output papers.json
python src/ingestion/pdf_downloader.py --input papers.json --cache-dir data/cache
```

These utilities may contact external services when explicitly run. The maintained
Streamlit workflow reaches them only through explicit search and confirmed preparation
service boundaries, never through passive startup or rerun.

## License

Licensing terms are not currently provided in a tracked repository file.
