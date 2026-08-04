# Evaluation Task 5 — retrieval-only ablation

Task 5 isolates the retrieval layer. It does not call the extraction or synthesis provider and it
does not require Tasks 2–4 to be complete. It requires only the validated local Task 1 PDFs,
corpus authority, and Python retrieval dependencies.

## Frozen one-factor-at-a-time plan

The tracked plan is `benchmark/retrieval_ablation_v1.json`. It evaluates ten audited questions
under eight configurations:

| Key | Chunk size | Overlap | Top-K | Embedding model |
|---|---:|---:|---:|---|
| `baseline` | 512 | 64 | 5 | `all-MiniLM-L6-v2` |
| `chunk-256` | 256 | 64 | 5 | `all-MiniLM-L6-v2` |
| `chunk-768` | 768 | 64 | 5 | `all-MiniLM-L6-v2` |
| `overlap-32` | 512 | 32 | 5 | `all-MiniLM-L6-v2` |
| `overlap-128` | 512 | 128 | 5 | `all-MiniLM-L6-v2` |
| `top-k-3` | 512 | 64 | 3 | `all-MiniLM-L6-v2` |
| `top-k-10` | 512 | 64 | 10 | `all-MiniLM-L6-v2` |
| `embedding-l12` | 512 | 64 | 5 | `all-MiniLM-L12-v2` |

There are 80 retrieval runs: ten questions multiplied by eight configurations. Configurations
sharing chunking and embedding settings share one retained materialization. The validated Task 1
corpus/index is reused directly for the baseline and both Top-K variants; five additional private
variant indexes are built, for six materializations total.

## Evaluation authority

The benchmark questions contain paper-level relevance labels:

- `2`: primary evidence for the question;
- `1`: related contextual evidence;
- `0`: not relevant to the requested claim.

Task 5 therefore measures retrieval at **paper level**. It does not claim chunk-level relevance,
because the benchmark does not contain independently audited relevance labels for every chunk.

Reported metrics are:

- primary recall: fraction of label-2 papers retrieved;
- context recall: fraction of label-1-or-2 papers retrieved;
- graded precision: mean retrieved relevance after scaling labels to `[0, 1]`;
- nDCG: rank-sensitive graded relevance;
- primary MRR: reciprocal rank of the first label-2 paper;
- paper coverage: unique retrieved papers divided by the five-paper corpus;
- chunk redundancy: duplicate-paper share among retrieved chunks;
- retrieval latency: measured query embedding, FAISS search, reranking, and deduplication time.

Similarity scores are not compared directly across embedding models because their score scales
are not guaranteed to be calibrated identically.

## Preflight

Task 1 must already validate:

```bash
python scripts/prepare_benchmark_corpus.py --validate-only
```

Then run:

```bash
python scripts/run_retrieval_ablation.py preflight
```

A ready preflight reports:

```text
question_count: 10
configuration_count: 8
retrieval_run_count: 80
unique_index_materialization_count: 6
provider_calls_required: 0
private_corpus_valid: true
pdfs_available: true
execution_ready: true
```

## First execution

The alternative embedding model may need to be downloaded:

```bash
python scripts/run_retrieval_ablation.py execute \
  --authorize-model-downloads
```

The command retains the validated Task 1 corpus/index as the baseline, parses the exact five local
PDFs for the five non-baseline materializations, embeds those variants, builds normalized
`IndexFlatIP` indexes, executes all ten frozen queries per configuration, and writes content-free
result artifacts. Private chunks and indexes remain under the ignored
`data/evaluation/` tree.

## Offline rerun

After both embedding models exist in the local model cache:

```bash
python scripts/run_retrieval_ablation.py execute --offline
```

Completed item files and valid index materializations are reused. Delete the Task 5 output root
only when an intentional full rebuild is required.

## Status and outputs

```bash
python scripts/run_retrieval_ablation.py status
```

A complete run reports:

```text
completed: true
item_count: 80
configuration_count: 8
```

Private outputs:

```text
data/evaluation/benchmark-v2-retrieval-ablation/
├── private-materializations/<materialization-id>/
│   ├── chunks.json
│   ├── metadata.json
│   ├── index.faiss
│   └── manifest.json
├── items/<configuration>/<question-id>.json
├── retrieval-ablation-items.json
├── retrieval-ablation-items.csv
├── retrieval-ablation-summary.json
├── retrieval-ablation-summary.csv
└── retrieval-ablation-manifest.json
```

Inspect the aggregate comparison:

```bash
python -m json.tool \
  data/evaluation/benchmark-v2-retrieval-ablation/retrieval-ablation-summary.json
```

The summary reports each configuration, per-dimension metrics, overall metrics, resource facts,
and deltas from the baseline. It stores chunk IDs, paper IDs, hashes, and scores, but not PDF text
or full chunk text in the public repository.

## Interpretation

Task 5 answers questions such as:

- whether smaller or larger chunks improve relevant-paper recall;
- whether overlap improves retrieval or mostly increases redundancy;
- whether increasing Top-K adds relevant evidence or noise;
- whether the larger MiniLM encoder improves ranking enough to justify its cost.

It does not measure final prose quality. End-to-end quality still requires Tasks 2–4: provider
output, BERTScore, citation support, grounding, numerical preservation, and human review.
