# Application usage

## Start the application

Run:

```bash
streamlit run app/streamlit_app.py
```

The public application is a guided literature-review generator. Cold startup and passive
reruns do not search arXiv, download or parse papers, prepare a selected subcorpus, build an
index, retrieve evidence, run analysis, or call a provider. Provider credentials remain in the
process environment only and never enter application state.

## Complete a literature review

The visible journey is the same for both source modes:

1. Choose **Fixed corpus** or **arXiv** under **Source**.
2. Enter a **Topic**.
3. For arXiv, choose **Search papers** explicitly. Editing the topic or rerunning the app does
   not search automatically.
4. Under **Choose papers**, select at least two papers.
5. Under **Canonical dimensions**, keep all five defaults or choose a non-empty subset of
   `Problem`, `Method`, `Dataset`, `Results`, and `Limitations`.
6. Choose **Generate literature review** once.
7. Read the **Literature review** first, followed by the exact selected paper titles and
   formatted references.
8. If any selected dimension is degraded, partial, or failed, review the single concise quality
   notice. Every result is a generated draft requiring human verification; it is not a
   systematic review or publication-ready manuscript.
9. Use **Download review Markdown** and **Download BibTeX**.
10. Choose **Start another review** for a fresh guided journey.

The fixed catalog loads automatically from validated local corpus metadata. This is a local,
read-only catalog operation: it does not derive or persist a selected subcorpus and does not
inspect or build an index. arXiv search is metadata-only and occurs only after the explicit
Search action. Generate is the sole action that enters source preparation, compatible-index,
analysis, and review-generation services.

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

Both downloads are in-memory derived views of the same validated canonical workspace. They are
available by default with every displayed result, remain byte-identical across passive reruns,
and require no temporary export file. Canonical JSON remains the internal source of truth and is
not publicly downloadable.

## Start another review and recovery

**Start another review** clears the guided portable record, source/topic/paper/dimension widget
values, retained result, guided runtime services, and retained arXiv search authority. The fresh
journey starts with **Fixed corpus**, an empty topic, no selected papers, and all five canonical
dimensions selected.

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
