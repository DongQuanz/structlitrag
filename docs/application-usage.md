# Application usage

## Start the application

Run:

```bash
streamlit run app/streamlit_app.py
```

The application starts in a truthful not-ready state. Startup and passive reruns do not
load a corpus, build an index, retrieve records, call a provider, load source excerpts, or
perform network work.

## Inspect the fixed/local corpus

The default local inputs are:

- `data/corpus_manifest.json`
- `data/chunks/chunks.json`
- `data/index`

Choose **Load and inspect fixed/local corpus**. The readiness result reports bounded,
portable identity and status information.

- A compatible index is reused.
- A missing index exposes an explicit build action.
- A stale or corrupt index exposes an explicit rebuild action.
- A malformed or missing corpus remains not ready with a stable failure code and safe
  action.
- A missing runtime index handle cannot be treated as ready even if portable state claims
  otherwise.

Build/rebuild may load local embedding/index dependencies and mutate the local index only
after that explicit action. It is never an automatic recovery step.

## Build a topic-selected corpus

Choose **Topic to review**, enter a research topic and bounded result limit, then choose
**Search arXiv metadata**. Search normalizes metadata only; it does not download PDFs,
parse content, build an index, retrieve evidence, or call an analysis provider.

Select the desired results and choose **Prepare exact corpus plan**. The summary freezes
the selected versioned paper IDs and order, metadata, parser/chunker configuration,
validated PDF cache reuse or download actions, and active identities. Changing any of
those values, including cache availability before confirmation, invalidates the plan.

Choose **Confirm exact corpus plan** only after reviewing it. Each paper then reports
visible acquisition/parsing/chunking progress and a final state. Cache reuse and download
states reflect the actual acquisition event. Individual failures are recoverable, but at
least two usable papers are required. A failed candidate never replaces the active
corpus. A matching finalized corpus is reused.

Finally choose **Build or reuse compatible index**. Activation occurs only after the
finalized corpus and index pass compatibility validation.

## Prepare an analysis

Enter a topic, select a canonical dimension, and choose one of:

- **Prepare one dimension**
- **Prepare all five dimensions**

The five canonical dimensions are `Problem`, `Method`, `Dataset`, `Results`, and
`Limitations`.

Preparation validates the current corpus/index identities and displays the exact scope,
run identities, duplicate state, and conservative provider-attempt bound. It makes no
provider call. Preparation does not itself execute the analysis.

The action buttons are currently in the sidebar. If the sidebar is collapsed, expand it
to prepare or confirm a plan. This is a known discoverability limitation; the two-step
authority boundary is intentionally retained.

## Confirm execution

Review the prepared plan and choose **Confirm and execute prepared analysis**. Confirmation
authorizes only that exact plan. Changing the topic, scope, dimension, readiness identity,
or relevant configuration invalidates the pending plan and requires preparation again.

One-dimension and all-five work use the same application service. All-five work runs in
canonical order and persists each completed dimension before starting the next. A later
failure therefore preserves earlier completed runs.

A duplicate completed logical run is rejected before retrieval or provider work unless
the prepared plan includes a separately confirmed, one-shot authorization for that exact
logical identity.

## Understand result states

Workspace outcomes:

| State | Meaning |
| --- | --- |
| `not_run` | No selected analysis has run. |
| `success` | Selected work completed without degraded output. |
| `partial` | Some work completed while another item/dimension was incomplete or failed. |
| `degraded` | A safe fallback result is present and explicitly marked. |
| `failed` | No accepted successful result exists for the attempted scope. |

Run outcomes remain `success`, `partial`, `degraded`, or `failed`. A repaired synthesis
can have run status `success` while its synthesis stage explicitly reads
`success_after_repair`.

Evidence and generation states remain independent:

| Contract | States |
| --- | --- |
| Evidence | `usable`, `unavailable` |
| Extraction | `success`, `degraded`, `not_run` |
| Provenance | `available`, `unavailable` |
| Generation | `claude_haiku`, `claude_sonnet`, `local_fallback`, `none` |

An unavailable-evidence record, local fallback, validation failure, repair failure, or
insufficient-context result cannot display as ordinary success.

## Inspect evidence and source trace

Run detail exposes the canonical run ID, paper ID, retrieval reference, source chunk ID,
retrieval score, and stored character offset when available. A null offset remains
unavailable.

Choose the explicit source action to load an excerpt for the currently selected corpus,
run, and paper. The source loader fails closed if the source is absent or its identity
does not match the selected evidence. Loaded excerpts are runtime-only and are cleared by
reset.

The retrieval score is not confidence or claim support. The source trace is chunk-level;
it does not establish sentence entailment or a PDF page number.

## Read the literature matrix

The matrix contains one row per canonical paper and one column per canonical dimension.
Each cell has one of four states:

- `evidence`
- `unavailable`
- `not_run`
- `structural_error`

Cells use only per-paper extraction records from an explicitly selected run. Duplicate
logical run instances remain distinguishable by exact run ID. Cross-paper final synthesis
is shown separately and never appears as cell content.

Historical runs remain stored when the active corpus or index changes. Only exact matches
for both active identities appear in completed-run selectors, matrix choices, outcomes,
and exports.

## Export contracts

The **Review / Export** step becomes available after validated analysis runs and a
literature matrix exist. Choose **Prepare review and exports** explicitly.

- Canonical JSON is the sole source of truth.
- The JSON loader validates exact version-1 fields and canonical bytes.
- Markdown is a deterministic, noncanonical view derived from the JSON workspace.
- Citation text and BibTeX derive from the same validated workspace.
- The literature-review draft retains selected dimension syntheses, failure warnings,
  evidence-matrix cells, and references from the same workspace.
- BibTeX uses truthful `@misc` entries and one deterministic key per canonical paper.

The renderers do not infer DOI, venue, journal/conference status, pages, or publication
status. CSV, LaTeX, IEEE, APA, and MLA rendering are not implemented.

The review is a generated draft requiring human verification. It is not a systematic
review or publication-ready manuscript.

## Provider credential handling

No provider credential is needed for startup, readiness inspection, plan preparation,
reset, export rendering, or passive reruns.

For an explicitly confirmed provider-backed analysis, provide the configured provider
credential through the process environment. Do not enter its value into application
fields or repository files. It must never enter session/portable state, an export,
artifact, log, prompt record, or error record.

## Reset and recovery

**Reset workspace** clears application-owned portable/session selections, search results,
prepared plans, runtime handles, progress, cached source excerpts, and run presentation
state. It does not delete local corpora, cached PDFs, chunks, indexes, or user-generated
files.

Invalid portable state is rejected and restored through bounded safe state. Passive
recovery does not call providers, retrieval, source loading, index mutation, or network
services.

## Deferred behavior

The current application does not provide public deployment, arbitrary upload, public
ingestion, authentication, production concurrency, benchmark execution, evaluation
results, DOI enrichment, venue inference, page mapping, or release controls. Benchmark
execution, formal evaluation, release, and deployment have not occurred.
