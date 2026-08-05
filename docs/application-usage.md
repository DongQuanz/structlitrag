# Application usage

The UI is intentionally explicit: opening the app, navigating between panes, changing language or appearance, and rerendering state do not search, download, index, call a model, or start a review.

## Requirements

- Python 3.11 or newer;
- dependencies from `requirements-dev.txt`;
- network access to arXiv for paper discovery;
- the required model-provider credential configured in the local process environment.

Start the application from the repository root:

```bash
python -m app.gradio_app
```

Open `http://127.0.0.1:7860/`. The server binds to localhost and does not create a public share link.

## Find papers

1. Enter a research topic in **Find papers** and choose **Search**.
2. Review the returned title, authors, year, categories, abstract preview, arXiv identifier, and source version.
3. Select papers from the search results and choose **Add selected**.
4. Repeat the search if another discovery query is useful. Earlier retained metadata remains available for the current basket.
5. Keep between 2 and 10 papers in the basket. Use **Remove**, **Move up**, or **Move down** to finalize the order.
6. Choose **Continue**.

The basket stores exact paper identities, including the source version. It does not accept arbitrary filesystem paths or arbitrary file uploads through the public UI.

## Configure the review

Enter the comparison topic or research question independently of the discovery query. Select one or more canonical dimensions:

- `Problem`
- `Method`
- `Dataset`
- `Results`
- `Limitations`

Choose **Generate** only after the basket, topic, and dimensions are correct. Generation is explicit and requires the Anthropic credential. The review service prepares or reuses a compatible local corpus/index, retrieves bounded evidence, runs per-paper extraction, and then produces cross-paper synthesis.

## Inspect results

The Results step presents three views:

- **Literature Matrix**: one evidence-derived cell for each selected paper and requested dimension;
- **Related Work**: a separate cross-paper synthesis draft;
- **References**: deterministic citation identities and supplied paper metadata.

The UI preserves an explicit distinction between evidence, unavailable content, structural errors, partial runs, degraded runs, and failed runs. A retrieval value is a ranking signal, not a confidence or factuality score. Evidence references identify the retrieved source set but do not establish sentence-level entailment.

## Downloads

Use the result export control to generate the available derived views:

- Literature Matrix as CSV, Markdown, or LaTeX;
- Related Work as Markdown or LaTeX;
- references as BibTeX;
- citation text where exposed by the result adapter.

Canonical JSON is the validated workspace representation from which these public views are derived. Exports preserve supplied paper metadata and do not invent DOI, venue, page, or publication facts.

## Change language or appearance

The UI provides English and Vietnamese copy plus light/dark appearance controls. These controls preserve the basket, configuration, and completed result. They do not start a new search or review run.

## Start another review

Choose **New review** to reset the guided session. Reset clears application-owned selections, search summaries, configuration, and result state. It does not delete finalized local corpora, reusable local indexes, or other local runtime data.

## Failure and recovery

When generation cannot complete, invalid download actions remain hidden and the UI presents a bounded recovery message. Depending on the failure, the safe recovery is to:

1. verify the local model-provider credential and network access;
2. return to configuration and correct the topic or dimensions;
3. rerun Search if the retained arXiv authority is stale or unavailable;
4. select at least two valid papers and choose **Generate** again.

The application does not silently reuse a changed search result, paper selection, corpus, index, or review configuration.

## Source boundary

The public discovery flow is arXiv-based. Arbitrary file upload and direct filesystem selection are not available in the public UI.

## Review limits

The generated draft requires human verification against the original papers. StructLitRAG is not a systematic review and does not replace source reading, methodological appraisal, citation checking, or academic judgment.
