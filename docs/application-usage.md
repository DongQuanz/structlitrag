# Application usage

## Start the application

Run:

```bash
python -m app.gradio_app
```

Open `http://127.0.0.1:7860/`. The public application is a local bilingual Gradio
literature-review workspace. Cold startup and passive callbacks do not search arXiv, download or
parse papers, prepare a selected subcorpus, build an index, create embeddings, retrieve evidence,
run analysis, or call a provider. Public sharing and Gradio analytics are disabled. Provider
credentials remain in the process environment only and never enter application state.

## Complete a literature review

The public application has one arXiv-focused journey:

1. In **Papers**, enter a discovery topic and choose **Search** explicitly. Editing the
   query, changing language/appearance, or navigating does not search automatically.
2. Select papers from the current results and add them to the basket. Repeated searches can
   contribute papers from different topics without clearing existing selections. Choose
   between two and ten exact versioned papers.
3. In **Configure**, enter the main review topic or research question independently of the
   discovery topics.
4. Select a non-empty subset of `Problem`, `Method`, `Dataset`, `Results`, and
   `Limitations`, then choose **Generate review** once.
5. In **Results**, inspect the **Literature Matrix** first. Each row represents a selected
   paper and each visible column represents a selected research dimension.
6. Use **Related Work** for the grounded narrative draft and **References** for formatted
   citations.
7. Export the Literature Matrix as CSV, Markdown, or LaTeX; export the Related Work draft
   as Markdown or LaTeX; export references as BibTeX.
8. Choose **Start new review** for a fresh guided journey.

English and Vietnamese application copy can be switched from the top bar. Source metadata
and generated review content are not translated. System, light, and dark appearance changes
preserve the exact basket, configuration, result, and download authority without operational
work.

The public interface does not expose fixed-corpus selection, model choice, chunk size,
overlap, top-K, embedding configuration, provider diagnostics, or benchmark controls. The
fixed/local corpus path remains available to internal services and deterministic evaluation.

## Deterministic arXiv discovery policy

Discovery policy `arxiv-discovery-v1` converts each normalized natural-language topic into a
pure query plan. It extracts a bounded, ordered set of literal terms and builds a primary
title-or-abstract query that requires the retained terms. The terms are quoted, so user text is
never treated as arXiv query syntax. The plan contains at most one deterministic relaxed query.
That query runs only when the primary pools contain fewer than two valid papers, and it does not
run after a transient pool failure such as rate limiting.

Each attempted query requests one bounded arXiv relevance pool and one bounded recent-submission
pool. Reciprocal-rank fusion with constant `60` combines the exact backend ranks; publication
year never replaces relevance order. The portable result retains each returned paper's relevance
rank, recent rank, and exact fractional fusion score. Exact versioned paper IDs remain canonical,
identical duplicates are deterministic, and conflicting metadata for one versioned ID is rejected.

One process-wide arXiv 4.0.0 client owns transport retry and spacing for every pool. It uses the
installed client's conservative three-second delay and one retry; discovery adds no nested retry
loop. Pool requests do not ask for extra raw results beyond their bounded pool limit. Search
results distinguish success, usable partial results, no results, temporary unavailability, and
general failure without retaining raw feeds or exception text.

Request identity includes the policy version and query-plan identity. Result identity additionally
binds attempted query identities, fallback use, pool attempt/failure counts, ordered portable paper
metadata, and rank contributions. Schema-version-1 request/result records migrate deterministically
to the current authority; their obsolete identities are never reused as current identities.

## Read the Matrix-first result

The Literature Matrix is the default result view because structured paper comparison is the
primary product output. Rows follow the selected-paper basket order. Columns follow the
selected canonical dimensions. A cell contains a safe grounded per-paper summary or an
explicit unavailable message; it never exposes run IDs, chunk IDs, grounding keys, model
names, retrieval references, corpus/index identities, or provider payloads.

The **Related Work** view contains the deterministic evidence-derived draft organized by the
selected dimensions. **References** contains the exact selected papers and their formatted
citations. Fully successful results have no quality warning. If one or more dimensions are
degraded, partial, or failed, the application shows one concise warning. The separate
human-verification disclaimer is always visible.

## Deterministic downloads

The result toolbar exposes six in-memory derived artifacts from the same validated canonical
workspace:

- `structlitrag-literature-matrix.csv` (`text/csv`)
- `structlitrag-literature-matrix.md` (`text/markdown`)
- `structlitrag-literature-matrix.tex` (`application/x-tex`)
- `structlitrag-related-work.md` (`text/markdown`)
- `structlitrag-related-work.tex` (`application/x-tex`)
- `structlitrag-references.bib` (`application/x-bibtex`)

The public Matrix renderers expose only paper metadata and selected-dimension summaries. The
Related Work and BibTeX renderers reuse the accepted citation projection. All artifacts are
deterministic derived views; canonical JSON remains the internal source of truth and is not
publicly downloadable.

## Start another review and recovery

**Start new review** clears the guided portable record, discovery queries, selected-paper
basket, review topic/dimensions, retained result, and retained arXiv search authority. The fresh
journey starts with an empty query and basket and all five canonical dimensions selected.
Locale and appearance are preserved.

Reset performs no search, download, parsing, corpus preparation, indexing, embedding, retrieval,
analysis, or provider work. The following fresh rerun may repeat the permitted local read-only
fixed-catalog load. Reset does not delete local corpus files, cached PDFs, finalized selected
corpora, chunks, compatible indexes, persisted analysis runs, or files the user already
downloaded.

If runtime authority for a retained search or generated result is missing, the application
fails closed and asks for an explicit Search or Generate action. It never silently repeats
operational work.

## Provider credentials and product limits

Provider credentials are supplied only through the configured process environment. Never enter
credential values into application fields or repository files. Credentials and secrets must not
enter portable session state, downloads, logs, prompts, or error records.

StructLitRAG does not claim to automate a systematic review or produce a publication-ready
manuscript. The public application does not provide arbitrary PDF upload, OCR, non-arXiv
discovery, accounts, shared workspaces, public deployment, benchmark execution, human
evaluation, or release controls.
