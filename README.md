<div align="center">

# StructLitRAG

**Dimension-Aware Retrieval-Augmented Generation for Traceable Academic Literature Synthesis**

[Overview](#overview) · [Quickstart](#quickstart) · [Workflow](#application-workflow) · [Documentation](#documentation)

</div>

---

## Overview

StructLitRAG is a local-first workspace for comparing academic papers across five canonical research dimensions:

`Problem` · `Method` · `Dataset` · `Results` · `Limitations`

The application helps a reviewer select papers, retrieve dimension-specific evidence, inspect a paper-by-dimension Literature Matrix, and export a traceable Related Work draft. It is designed to make evidence boundaries visible rather than hide uncertainty behind a single generated answer.

## Main capabilities

| Capability | Description |
| --- | --- |
| Structured comparison | Applies the same five dimensions to every selected paper |
| Evidence and Provenance | Retains paper and source-chunk references for generated results |
| Literature Matrix | Keeps per-paper extraction separate from cross-paper synthesis |
| Explicit result states | Preserves unavailable, partial, degraded, and failed outcomes |
| Portable workspace | Uses canonical JSON as the validated internal representation |
| Deterministic exports | Produces derived Markdown, LaTeX, citation text, and BibTeX |
| Human review boundary | Marks generated prose as a draft that requires verification |

## Outputs

### Literature Matrix

The matrix contains one cell for each selected paper and requested dimension. A cell is derived only from evidence associated with that paper.

### Related Work draft

Cross-paper synthesis is rendered separately from the matrix. This prevents a corpus-level interpretation from being confused with evidence extracted from an individual paper.

### Traceable references

The workspace retains source references and supports bounded citation rendering. Exported references use truthful `@misc` BibTeX and preserve only supplied metadata; the application does not invent venue, DOI, page, or publication information.

### Portable formats

The validated workspace can be rendered as:

- canonical JSON;
- derived Markdown;
- LaTeX;
- citation text;
- BibTeX;
- matrix CSV.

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

Open `http://127.0.0.1:7860/` in a browser.

## Application workflow

1. In **Papers**, use explicit arXiv search and add exact paper versions to the basket.
2. In **Configure**, enter the review topic, select at least one canonical dimension, and start generation explicitly.
3. In **Results**, inspect the Literature Matrix, Related Work draft, references, and downloads.

Changing the selected papers or review configuration invalidates stale output. Navigation, language changes, appearance changes, and ordinary rerenders do not start analysis.

## Architecture overview

```text
explicit paper selection
        ↓
validated local corpus
        ↓
compatible retrieval index
        ↓
dimension-aware retrieval
        ↓
per-paper evidence extraction
        ↓
cross-paper synthesis
        ↓
Literature Matrix + validated workspace
        ↓
review draft + deterministic exports
```

The Gradio layer emits user intents. Application services own corpus readiness, execution state, and persistence. Retrieval and synthesis modules operate behind those services. Output modules validate and render detached workspace records.

## Project structure

```text
StructLitRAG/
├── app/                    # Gradio interface and application coordination
├── src/
│   ├── application/       # requests, lifecycle, and workspace services
│   ├── ingestion/         # document acquisition and parsing
│   ├── indexing/          # embedding and index materialization
│   ├── retrieval/         # dimension-aware evidence retrieval
│   ├── synthesis/         # extraction and cross-paper synthesis
│   └── output/            # validation and deterministic exports
├── docs/                   # public product documentation
├── scripts/                # maintenance and validation commands
└── tests/                  # unit, integration, contract, and UI tests
```

## Verification

Run the repository checks before committing:

```bash
ruff check .
ruff format --check .
pytest -q
python scripts/check_artifacts.py
```

## Scope and limitations

StructLitRAG is a research aid, not an autonomous reviewer. Generated text may omit evidence, misstate a source, or require editorial correction. Retrieval similarity is not factual confidence, and a source reference does not prove sentence-level entailment. Human verification remains required before using the output in academic work.

The current application does not claim automatic systematic-review screening, arbitrary file upload, page-level citation mapping, or a finished academic manuscript.

## Documentation

- [Application usage](docs/application-usage.md) — paper selection, configuration, result states, exports, and reset behavior.
- [Architecture](docs/architecture.md) — component boundaries, data flow, and trust boundaries.
- [Artifact and security policy](docs/artifact-policy.md) — tracked-file rules and local-runtime exclusions.
- [Provenance and citation identity](docs/provenance-and-citation-identity.md) — evidence references and deterministic citation keys.

## License

Licensing terms are not currently provided in a tracked repository file.
