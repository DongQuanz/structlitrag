# Evaluation Tasks 1–4: exact corpus, frozen baseline, BERTScore, and manual audits

This document starts from a clean StructLitRAG repository checkout. The four tasks are
sequential authorities:

```text
Task 1 exact-five corpus/index
    ↓ required by
Task 2 frozen 20-item baseline
    ↓ required by
Task 3 frozen BERTScore evaluation
    ↓ required before the complete evaluation report
Task 4 blinded citation/grounding/numerical audits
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

Verify the packages needed across Tasks 1–4:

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

It fails closed when a PDF hash, paper order, parsed chunk identity, metadata value, per-paper
chunk count, vector shape, embedding contract, or index metadata differs from the frozen
authority. The tracked receipt at
`artifacts/evaluation/benchmark-v2-corpus-readiness.json` remains immutable.

The historical receipt used an explicitly `UNPINNED` sentence-transformer revision. Therefore,
raw floating-point FAISS bytes may differ across supported Torch, Sentence Transformers, and
FAISS builds even when the exact PDFs, chunks, metadata, model contract, vector count, and
IndexFlatIP structure match. The preparation command accepts only that narrow index-byte drift,
records it in `authority-comparison.json`, and uses the local index identity throughout Tasks 2–4.
Any corpus or metadata drift still fails closed.

### Validate Task 1

```bash
python scripts/prepare_benchmark_corpus.py --validate-only
```

Expected counts:

```text
paper_count: 5
chunk_count: 179
vector_dimension: 384
execution_ready: true
```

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

Edit the local file and replace the placeholders with conservative current rates per one million
tokens. The local file is ignored by Git.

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

## Interpretation boundary

BERTScore is a secondary semantic-similarity metric. It does not establish citation support,
factual correctness, grounding, or numerical preservation. Those are provided by Task 4 through retained evidence and blinded human judgments.
