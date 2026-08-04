# Application usage

## Start the application

From the repository root, run:

```bash
python -m app.gradio_app
```

Open `http://127.0.0.1:7860/` in a browser. Starting the interface does not search for papers or begin analysis.

## Paper selection

The public workflow uses arXiv metadata discovery:

1. Choose **Search arXiv**.
2. Review the returned metadata and exact version identifiers.
3. Select at least two papers and add them to the basket.
4. Repeat the search when papers from another discovery topic are needed.

The application also retains a fixed corpus path for controlled local use. The public interface does not expose arbitrary file upload or direct filesystem selection.

## Configure the review

Enter the main comparison topic or research question independently of the discovery query. Select one or more canonical dimensions:

- `Problem`
- `Method`
- `Dataset`
- `Results`
- `Limitations`

Choose **Generate literature review** only after the basket and selected dimensions are correct. Generation is explicit; navigation and appearance changes do not trigger it.

## Inspect results

The Results step presents:

- a paper-by-dimension Literature Matrix;
- a separate Related Work draft;
- formatted references;
- visible partial, unavailable, degraded, or failed states when applicable.

A retrieval value is a ranking signal, not a confidence or factuality score. Evidence references identify the retrieved source set but do not establish sentence-level entailment.

## Downloads

Use the result actions to:

- download review Markdown;
- download BibTeX;
- export the matrix as CSV, Markdown, or LaTeX;
- export the Related Work draft as Markdown or LaTeX.

Canonical JSON remains the validated workspace representation from which public exports are derived.

## Change language or appearance

Language and light/dark appearance controls preserve the basket, configuration, and completed result. These controls do not start a new run.

## Start another review

Choose **Start another review** to reset the guided session. Reset clears application-owned selections and result state; it does not delete finalized local corpora or reusable local indexes.

## Failure and recovery

When generation cannot complete, the interface hides invalid download actions and presents a bounded recovery message. Correct the paper selection or configuration, then explicitly generate again.

## Review limits

The generated draft requires human verification. StructLitRAG is not a systematic review and does not replace source reading, methodological appraisal, or academic judgment.
