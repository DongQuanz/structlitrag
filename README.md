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

The default application is a bilingual, three-step Gradio workspace for explicit
metadata-only arXiv discovery. It is a local research application, not a public hosted
service or production deployment. The public journey is intentionally minimal: select
papers, configure the comparison, then inspect a Literature Matrix and Related Work draft.

## Why StructLitRAG?

StructLitRAG is designed for structured, traceable comparison:

| Capability | What it provides |
| --- | --- |
| Five-dimension analysis | A consistent view of each paper's problem, method, dataset, results, and limitations |
| Shared analysis service | The same application path for one selected dimension or all five |
| Evidence traceability | Paper, retrieval, and source-chunk references retained with each result |
| Matrix/synthesis separation | Per-paper extraction in matrix cells; cross-paper synthesis in its own view |
| Truthful outcomes | Partial, degraded, failed, unavailable, and not-run states remain visible |
| Portable outputs | Internal canonical JSON plus public deterministic Markdown, BibTeX, and LaTeX |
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
- deterministic LaTeX derived from the same validated result;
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
python -m app.gradio_app
```

Open `http://127.0.0.1:7860/`. Startup is passive and local sharing is disabled by
default. It does not search arXiv, download or parse a PDF, build an index, create an
embedding, retrieve evidence, or execute a provider/model call. No provider credential is
required to open the application.

The fixed/local workflow uses these default inputs:

- corpus manifest: `data/corpus_manifest.json`
- chunks: `data/chunks/chunks.json`
- index root: `data/index`

Generated corpora, PDFs, chunks, indexes, caches, and synthesis output are local runtime
data and must not be committed.

The frozen review benchmark has a separate local-only exact-five preparation gate. Its portable
readiness receipt is tracked at
`artifacts/evaluation/benchmark-v2-corpus-readiness.json`. Rebuild from the application's PDF
cache with `python scripts/prepare_benchmark_corpus.py --from-app-cache`, or reacquire the exact
versions with `python scripts/prepare_benchmark_corpus.py --download-arxiv`. The frozen
baseline, BERTScore, manual-audit, retrieval-ablation, and selected end-to-end-ablation procedures are documented in
[Evaluation Tasks 1–7](docs/evaluation-pipeline.md).

## Application workflow

The public application has three steps:

1. In **Papers**, search arXiv explicitly and add exact versioned papers to a persistent
   basket. Repeated searches can contribute papers from different discovery topics. Choose
   between two and ten papers.
2. In **Configure**, enter the main review topic or research question independently of the
   discovery topics, then select a non-empty subset of `Problem`, `Method`, `Dataset`,
   `Results`, and `Limitations`. Choose **Generate review** once.
3. In **Results**, inspect the **Literature Matrix** first, then the **Related Work Draft**
   and formatted **References**. Export the matrix as CSV, Markdown, or LaTeX; export the
   Related Work draft as Markdown or LaTeX; export references as BibTeX.

Language and appearance controls live in the top bar. English/Vietnamese and
light/dark changes preserve the basket, configuration, and completed result. Those
changes and step navigation are passive. Changing the paper basket or review configuration
invalidates stale output and requires another explicit Generate action. Internal evidence,
provenance, canonical JSON, retrieval diagnostics, and model configuration remain retained
programmatically rather than exposed as public controls.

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
public Literature Matrix + Related Work draft + references + deterministic exports
```

Layer ownership stays deliberately clear:

| Layer | Responsibility |
| --- | --- |
| Gradio presentation | Bilingual arXiv paper selection, minimal review configuration, Matrix-first results, recovery, and downloads |
| Application services | Corpus/index lifecycle, requests, run persistence, progress, duplicate guards, and provenance |
| Retrieval and synthesis | Dimension-aware retrieval, per-paper extraction, and cross-paper synthesis boundaries |
| Output | Matrix assembly, JSON validation/persistence, Markdown, review draft, citation text, and BibTeX |

Gradio callbacks emit deliberate intents and do not call provider SDKs or FAISS directly.
Source modules under `src/` do not depend on `app/`. Output renderers consume
validated, detached workspace records.

See [Architecture](docs/architecture.md) for the detailed dependency and trust
boundaries.

## Project structure

The maintained repository is organized around the application, service, and output
layers:

```text
StructLitRAG/
├── app/
│   ├── gradio_app.py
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

JSON remains the canonical internal portable workspace. Public review Markdown, BibTeX,
and LaTeX are deterministic derived views of validated workspace records.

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
- Source traceability is chunk-level, not sentence- or page-level verification.
- Scanned or low-text PDFs do not have an OCR fallback.
- DOI and venue enrichment are not implemented.
- IEEE, APA, MLA, CSV, PDF, DOCX, and presentation output are not implemented.
- The generated review is a draft requiring human verification, not a systematic review
  or a manuscript ready for submission.
- Authentication, public deployment, and production concurrency are not provided, and no
  production-readiness claim is made.
- The repository contains evaluation runners and frozen plans, but no numerical benchmark,
  BERTScore, manual-audit, or ablation result is claimed until those local workflows complete.

## Documentation

- [Application usage](docs/application-usage.md) — local workflow, state meanings,
  evidence inspection, and recovery.
- [Architecture](docs/architecture.md) — layer ownership, analysis flow, and trust
  boundaries.
- [Artifact and security policy](docs/artifact-policy.md) — tracked-artifact allowlists
  and privacy rules.
- [Evaluation Tasks 1–7](docs/evaluation-pipeline.md) — rebuild the exact-five source
  authority, execute the frozen baseline, compute pinned BERTScore, run blinded manual audits,
  execute the retrieval-only ablation, compare selected configurations end to end, and generate the consolidated comparison report.
- [Manual audit workflow](docs/evaluation-manual.md) — citation support, grounding, numerical
  preservation, and human-rubric review.

## Ingestion utilities

The repository includes separate command-line utilities for arXiv search and PDF
download:

```bash
python src/ingestion/arxiv_search.py --query "vision transformer" --n 5 --output papers.json
python src/ingestion/pdf_downloader.py --input papers.json --cache-dir data/cache
```

These utilities may contact external services when explicitly run. The maintained Gradio
workflow reaches equivalent boundaries only through explicit Search or Generate actions,
never through startup, pane navigation, locale/appearance changes, or passive rendering.

## License

Licensing terms are not currently provided in a tracked repository file.
