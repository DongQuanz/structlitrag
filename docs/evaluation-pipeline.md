# Evaluation Tasks 1–7: frozen baseline, audits, ablations, and report

This document starts from a clean StructLitRAG repository checkout. Tasks 1–4 form the frozen baseline evaluation chain. Task 5 branches from Task 1 and evaluates retrieval without model calls. Task 6 then selects three Task 5 configurations for model-backed end-to-end comparison:

```text
Task 1 exact-five corpus/index
    ↓ required by
Task 2 frozen 20-item baseline
    ↓ required by
Task 3 frozen BERTScore evaluation
    ↓ required before the complete evaluation report
Task 4 blinded citation/grounding/numerical audits

Task 1 exact-five PDFs/local materialization
    ↓ independently required by
Task 5 retrieval-only ablation
    ↓ selects three configurations for
Task 6 selected end-to-end ablation

Tasks 1–6 completed retained artifacts
    ↓ consolidated by
Task 7 comparison tables and evaluation report
```

Task 3 cannot be executed against arbitrary application output. It consumes the exact twenty
completed terminal records produced by Task 2 and compares each dimension section with the
pre-output audited support reference bound in `benchmark/questions_v2.json`.

## Runtime setup

Create one project environment and install the complete requirements:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Verify the packages needed across Tasks 1–7:

```bash
python - <<'PY'
import anthropic
import bert_score
import faiss
import sentence_transformers
import tiktoken
import torch
import transformers
print("evaluation runtime: ready")
PY
```

All generated evaluation content is private and ignored by Git under `data/evaluation/`.

## Task 1 — prepare the exact five-paper corpus and index

The frozen paper versions are:

```text
1809.04281v3
2002.00741v1
2206.03003v2
2209.15001v3
2309.01692v1
```

The web application caches successfully downloaded selected PDFs at:

```text
data/cache/topic-workspaces/pdf-cache/
```

The cache is opportunistic: it contains only papers that have been selected and prepared in the
current local repository. It is not the benchmark authority.

### Option A — reuse the application cache

Use this only when all five exact versioned files are already present:

```bash
python scripts/prepare_benchmark_corpus.py --from-app-cache
```

Use an explicit cache path when the application was run from another checkout:

```bash
python scripts/prepare_benchmark_corpus.py \
  --from-app-cache /absolute/path/to/other/structlitrag/data/cache/topic-workspaces/pdf-cache
```

### Option B — reacquire the exact versions from arXiv

Use this after deleting the application cache:

```bash
python scripts/prepare_benchmark_corpus.py --download-arxiv
```

This command performs the following accepted pipeline:

```text
exact versioned arXiv PDFs
→ PDF validation and parsing
→ chunk size 512 / overlap 64
→ accepted sentence-transformer embedding
→ normalized IndexFlatIP FAISS index
→ frozen corpus authority validation + local index structural validation
```

It fails closed when the exact paper order, versioned PDF hashes, bibliographic metadata,
per-paper chunk counts, chunk schema, vector shape, embedding contract, index-to-chunk alignment,
rights policy, or local manifest validation fails. The historical receipt at
`artifacts/evaluation/benchmark-v2-corpus-readiness.json` remains immutable.

The historical receipt did not pin the PyMuPDF parser package version or the exact
Sentence Transformers model revision. Consequently, the same exact PDF bytes can produce the
same accepted chunk counts while text-block ordering, character offsets, serialized chunk hashes,
and floating-point FAISS bytes differ across supported runtimes. Task 1 now distinguishes:

- frozen source authority: exact paper IDs, order, metadata, and PDF hashes;
- validated local materialization: locally parsed chunks, metadata, manifests, and FAISS index;
- historical byte reproduction: an audit fact, not a prerequisite when unpinned dependencies drift.

Differences are accepted only in fields derived from parsed chunk text, index metadata, or FAISS
bytes. They are retained in `authority-comparison.json`. Tasks 2–5 bind to the validated local
`readiness_id`, `corpus_id`, and `index_id`; immutable source or structural drift still fails.

### Validate Task 1

```bash
python scripts/prepare_benchmark_corpus.py --validate-only
```

Expected counts and authority state:

```text
paper_count: 5
chunk_count: 179
execution_ready: true
tracked_authority.frozen_source_pdf_match: true
tracked_authority.local_corpus_valid: true
tracked_authority.local_index_valid: true
```

`tracked_chunk_reproduction_match` may be `false` on a newer PyMuPDF runtime. That is now an
explicitly recorded local-materialization fact rather than a Task 1 failure.

Private output:

```text
data/evaluation/benchmark-v2/
├── pdf-cache/
├── corpus/
│   ├── chunks.json
│   └── manifest.json
├── index/
│   ├── active.json
│   └── generations/<generation>/
│       ├── index.faiss
│       ├── metadata.json
│       └── manifest.json
├── readiness.json
└── authority-comparison.json
```

## Task 2 — execute the frozen baseline

Task 2 contains 20 dimension items: ten logical case/dimension items, each executed through the
paired `fixed_local` and offline `arxiv_replay` source authorities.

### Create the local pricing authority

```bash
cp benchmark/baseline_pricing.example.json benchmark/baseline_pricing.local.json
```

The tracked example uses one conservative shared ceiling for the two frozen models:

```json
{
  "currency": "USD",
  "unit_tokens": 1000000,
  "input_rate": "3",
  "output_rate": "15"
}
```

The rates are **dollars per one million tokens**, not dollars per one billion tokens and not
micro-dollars. Values such as `2000` and `6000` therefore mean $2,000 and $6,000 per million
tokens and are rejected as a unit error. The local file is ignored by Git.

### Configure the provider credential

```bash
export ANTHROPIC_API_KEY='your-key'
```

Confirm presence without printing the key:

```bash
python - <<'PY'
import os
print("ANTHROPIC_API_KEY configured:", bool(os.getenv("ANTHROPIC_API_KEY")))
PY
```

### Run the no-call preflight

```bash
python scripts/run_baseline_benchmark.py preflight \
  --pricing benchmark/baseline_pricing.local.json
```

The preflight validates Task 1, all frozen requests, both prepared source adapters, dependencies,
pricing identity, plan identity, and key presence. It makes no provider call.

### Execute and resume

```bash
python scripts/run_baseline_benchmark.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls
```

The runner is append-only and resumable. Re-run the exact same command after an interruption.
Completed terminal items are not delivered again.

When `diagnose` reports a retained result without a terminal, finalize that result locally before
making another provider call:

```bash
python scripts/run_baseline_benchmark.py reconcile \
  --pricing benchmark/baseline_pricing.local.json
```

A `stopped_unknown_execution` item means a reservation was written but no trustworthy receipt was
retained. Diagnose it before retrying:

```bash
python scripts/run_baseline_benchmark.py diagnose
```

When the report shows zero completed items, archive the failed attempt while acknowledging that the
first provider request may have been charged:

```bash
python scripts/run_baseline_benchmark.py recover \
  --acknowledge-possible-charge
```

Correct the pricing file, run preflight again, then execute. Recovery never deletes the old output;
it renames it to a timestamped quarantine directory.

### Inspect Task 2

```bash
python scripts/run_baseline_benchmark.py status \
  --pricing benchmark/baseline_pricing.local.json
```

Task 3 requires:

```text
completed: true
item_count: 20
status_counts.completed: 20
```

Private baseline output:

```text
data/evaluation/benchmark-v2-baseline/
```

## Task 3 — execute frozen BERTScore

The pinned metric authority is:

```text
package: bert-score 0.3.13
model: roberta-large
layer: 17
language: English
IDF: disabled
baseline rescaling: enabled
```

For each completed Task 2 terminal item, the evaluator:

1. selects the audited support-subset reference for the exact case and dimension;
2. extracts only the matching canonical Related Work section;
3. removes Markdown citation markers without rewriting substantive words;
4. verifies the frozen reference identity;
5. computes precision, recall, and F1;
6. aggregates overall, by dimension, by source mode, and by case;
7. records fixed-local versus replay F1 deltas;
8. writes content-free score artifacts containing hashes rather than candidate/reference text.

### BERTScore preflight

```bash
python scripts/run_bertscore.py preflight
```

Expected ready state:

```text
baseline_complete: true
item_count: 20
bert_score_installed: true
package_version_matches: true
torch_installed: true
transformers_installed: true
execution_ready: true
```

### First execution, allowing the pinned model download

```bash
python scripts/run_bertscore.py execute --authorize-model-download
```

### Later execution with no model download

Use this only after `roberta-large` and the BERTScore baseline files exist in the local Hugging
Face cache:

```bash
python scripts/run_bertscore.py execute --offline
```

### Inspect Task 3

```bash
python scripts/run_bertscore.py status
```

Read the aggregate result:

```bash
python -m json.tool \
  data/evaluation/benchmark-v2-bertscore/bertscore-summary.json
```

Private output:

```text
data/evaluation/benchmark-v2-bertscore/
├── bertscore-items.json
├── bertscore-items.csv
├── bertscore-summary.json
└── bertscore-manifest.json
```

The retained item artifacts contain identities, hashes, and metric values. They do not retain the
full generated answer or full reference answer.

## Task 4 — run blinded manual audits

Task 4 uses the completed Task 2 terminal/evidence records plus the exact Task 1 chunks. It does
not use BERTScore as a source of judgment.

Preflight and prepare:

```bash
python scripts/run_manual_audits.py preflight
python scripts/run_manual_audits.py prepare --annotator-id reviewer-01
```

Review in resumable sessions:

```bash
python scripts/run_manual_audits.py review --limit 20
python scripts/run_manual_audits.py status
```

After every unit has a decision:

```bash
python scripts/run_manual_audits.py summarize
```

See [Evaluation Task 4 — blinded manual audits](evaluation-manual.md) for the exact criteria,
private files, keyboard decisions, and interpretation.

## Task 5 — run retrieval-only ablation

Task 5 requires the validated Task 1 PDFs but does not require Task 2, Task 3, or Task 4 and makes
no extraction/synthesis provider calls.

```bash
python scripts/run_retrieval_ablation.py preflight
python scripts/run_retrieval_ablation.py execute --authorize-model-downloads
python scripts/run_retrieval_ablation.py status
```

After both embedding models are cached, use an offline rerun:

```bash
python scripts/run_retrieval_ablation.py execute --offline
```

The tracked one-factor-at-a-time plan evaluates chunk size, overlap, Top-K, and embedding model
across ten frozen questions and eight configurations. See
[Evaluation Task 5 — retrieval-only ablation](evaluation-retrieval-ablation.md) for metrics,
configuration values, outputs, and interpretation limits.

## Clean reruns

Task 1 can be rebuilt by deleting only its private root:

```bash
rm -rf data/evaluation/benchmark-v2
python scripts/prepare_benchmark_corpus.py --download-arxiv
```

Task 2 is resumable. Do not delete its output to resume it. Delete the baseline root only when an
intentional new benchmark execution is required:

```bash
rm -rf data/evaluation/benchmark-v2-baseline
```

Task 3 is deterministic for the same terminal records, pinned model/configuration, and software
environment. Recreate only its derived score artifacts with:

```bash
rm -rf data/evaluation/benchmark-v2-bertscore
python scripts/run_bertscore.py execute --offline
```

Task 4 is resumable. Do not rerun `prepare` after judgments have begun. To intentionally reset the
manual audit:

```bash
rm -rf data/evaluation/benchmark-v2-manual
python scripts/run_manual_audits.py prepare --annotator-id reviewer-01
```

Task 5 reuses valid materializations and completed item files. To intentionally rebuild every
retrieval variant:

```bash
rm -rf data/evaluation/benchmark-v2-retrieval-ablation
python scripts/run_retrieval_ablation.py execute --offline
```

## Interpretation boundary

BERTScore is a secondary semantic-similarity metric. It does not establish citation support,
factual correctness, grounding, or numerical preservation. Those are provided by Task 4
through retained evidence and blinded human judgments.

## Task 6 — selected end-to-end ablations

Task 6 consumes the complete 80-item Task 5 retrieval result. Its frozen policy selects:

1. the baseline configuration;
2. the strongest non-baseline configuration;
3. the weakest remaining configuration.

It evaluates five audited support questions, one per canonical dimension, for 15 total generation
items and at most 105 provider calls.

### Preflight

```bash
python scripts/run_end_to_end_ablation.py preflight \
  --pricing benchmark/baseline_pricing.local.json
```

### Execute or resume

```bash
python scripts/run_end_to_end_ablation.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls
```

### Diagnose or recover a zero-completion unknown boundary

```bash
python scripts/run_end_to_end_ablation.py diagnose
python scripts/run_end_to_end_ablation.py recover \
  --acknowledge-possible-charge
```

### Inspect generation status

```bash
python scripts/run_end_to_end_ablation.py status
```

Required state before scoring:

```text
generation_completed: true
item_count: 15
configuration_count: 3
```

### Compute Task 6 BERTScore

First model-backed metric run:

```bash
python scripts/run_end_to_end_ablation.py score \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-model-download
```

Later offline rerun:

```bash
python scripts/run_end_to_end_ablation.py score \
  --pricing benchmark/baseline_pricing.local.json \
  --offline
```

The generated comparison includes completion, success/degradation, citation validation, synthesis
contract compliance, token usage, latency, cost, and BERTScore by selected configuration. Task 4
remains the authority for human citation-support, grounding, numerical-preservation, and usefulness
judgments.

See [Evaluation Task 6](evaluation-end-to-end-ablation.md) for the retained artifact structure and
selection policy.

## Task 7 — comparison tables and evaluation report

Task 7 consumes the completed retained outputs from Tasks 1-6 and generates deterministic CSV,
Markdown, and JSON comparisons. It performs no provider or model calls.

### Preflight

```bash
python scripts/run_evaluation_report.py preflight
```

### Generate

```bash
python scripts/run_evaluation_report.py generate
```

### Inspect

```bash
python scripts/run_evaluation_report.py status
```

```bash
sed -n '1,240p' \
  data/evaluation/benchmark-v2-report/evaluation-report.md
```

See [Evaluation Task 7](evaluation-report.md) for the complete artifact list and interpretation
boundaries.
