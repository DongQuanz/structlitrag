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

The visible journey is the same for both source modes:

1. In **Papers**, choose **Fixed corpus** or **arXiv** under **Paper source**.
2. For arXiv, enter a discovery topic and choose **Search arXiv** explicitly. Editing the query,
   switching locale/appearance, or navigating does not search automatically. Repeated searches
   can contribute exact versioned papers to one arXiv basket.
3. Select at least two papers for the selected-paper basket. Fixed and arXiv authority cannot be
   mixed; switching a non-empty basket requires deliberate confirmation.
4. In **Review configuration**, enter the main review topic or question independently of the
   discovery topics.
5. Under **Review dimensions**, keep all five defaults or choose a non-empty subset of
   `Problem`, `Method`, `Dataset`, `Results`, and `Limitations`.
6. Continue to **Review and exports** and choose **Generate literature review** once.
7. Read the **Literature review** first, followed by the exact selected paper titles and
   formatted references.
8. If any selected dimension is degraded, partial, or failed, review the single concise quality
   notice. Every result is a generated draft requiring human verification; it is not a
   systematic review or publication-ready manuscript.
9. Use **Download review Markdown**, **Download BibTeX**, and **Download LaTeX**.
10. Choose **Start another review** for a fresh guided journey.

English and Vietnamese application copy can be switched at any point. Source metadata and review
content are not translated. System, light, and dark appearance changes preserve the exact basket,
configuration, result, and download authority without operational work.

The fixed catalog loads automatically from validated local corpus metadata. This is a local,
read-only catalog operation: it does not derive or persist a selected subcorpus and does not
inspect or build an index. arXiv search is metadata-only and occurs only after the explicit
Search action. Generate is the sole action that enters source preparation, compatible-index,
analysis, and review-generation services.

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

## Read the review-first result

The generated review draft is the primary result. It appears before the selected-paper list,
formatted references, downloads, and start-over action. Selected titles and references are
bound to the validated generation result rather than to widget values that may later change.

Fully successful results have no quality warning. If one or more selected dimensions are
degraded, partial, or failed, the application shows exactly one summary warning and does not
expose raw warnings, errors, provider diagnostics, or internal identities. The separate
human-verification disclaimer is always visible.

The public result does not provide evidence chunks, retrieval snapshots, matrix controls,
provider payloads, run/corpus/index identifiers, canonical JSON, workspace Markdown, or
citation-registry text. Those structured backend records remain internal and testable outside
the public UI.

## Deterministic downloads

**Download review Markdown** provides `structlitrag-literature-review.md` as `text/markdown`.
Its bytes are the accepted deterministic literature-review rendering of the validated canonical
workspace.

**Download BibTeX** provides `structlitrag-references.bib` as `application/x-bibtex`. It uses the
accepted deterministic citation renderer and truthful `@misc` entries. Missing optional
metadata is omitted; the application does not infer DOI, venue, journal, conference, pages, or
publication status.

**Download LaTeX** provides `structlitrag-literature-review.tex` as `application/x-tex` with
bounded deterministic escaping and no inferred metadata.

All three downloads are in-memory derived views of the same validated canonical workspace. They are
available by default with every displayed result, remain byte-identical across passive reruns,
and require no temporary export file. Canonical JSON remains the internal source of truth and is
not publicly downloadable.

## Start another review and recovery

**Start another review** clears the guided portable record, source/topic/paper/dimension values,
retained result, and retained arXiv search authority. The fresh journey starts with **Fixed
corpus**, an empty topic, no selected papers, and all five canonical dimensions selected. Locale
and appearance are preserved.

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
