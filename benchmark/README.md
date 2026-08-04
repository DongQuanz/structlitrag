# StructLitRAG review benchmarks

This directory contains two independent benchmark generations. They must not be mixed.

## Legacy question benchmark v1

`questions.json` is the preserved ten-question legacy artifact. Its questions refer to the
unversioned provisional paper IDs `2605.10978`, `2605.11861`, `2605.12099`, `2605.12332`, and
`2605.12474`. Those papers are not present in the current local chunks, index metadata, or PDF
cache. The v1 file is retained for provenance and is not an authority for review benchmark v2.

Its normative identity is the canonical-JSON SHA-256 below, which is independent of checkout
line endings:

```text
9e966bab03bcc6e6f51145cec94ab16660e6e410fe5c3ef4ad4cfddaf00690a3
```

For repository audit only, the LF Git-blob SHA-256 is
`fb70e6788dd3765b6d7d11f8ad69c2f420d7a5a80d97fd2f1f89cfcf46e1c821`; it is non-normative
because a Windows checkout may materialize CRLF line endings.

## Paired review benchmark v2

`cases_v2.json` freezes six logical review cases. Each logical case has two source runs in the
normative order `fixed_local`, then `arxiv_replay`. Both source runs bind the same five exact
paper versions, order, paper-set identity, topic, questions, and selected dimensions. Live
arXiv ranking is never benchmark truth.

The exact paper order is:

1. `1809.04281v3` — Music Transformer
2. `2002.00741v1` — Déjà vu: A Contextualized Temporal Attention Mechanism for Sequential Recommendation
3. `2206.03003v2` — Transformer-based Personalized Attention Mechanism for Medical Images with Clinical Records
4. `2209.15001v3` — Dilated Neighborhood Attention Transformer
5. `2309.01692v1` — Mask-Attention-Free Transformer for 3D Instance Segmentation

The case inventory is one all-five-dimension review plus one focused review for each canonical
dimension. The all-five case binds all ten audited v2 questions. The focused cases bind the
pre-output support subset `RBV2-Q001`, `RBV2-Q003`, `RBV2-Q005`, `RBV2-Q007`, and `RBV2-Q009`.
The subset is the lexicographically first audited question in each canonical dimension and
cannot be changed after output inspection without a new protocol and suite identity.

Frozen inventory:

| Item | Value |
|---|---:|
| Logical cases | 6 |
| Paired source runs | 12 |
| Scheduled dimension runs | 20 |
| Papers per dimension | 5 |
| Maximum logical provider calls | 140 |
| Maximum transport attempts | 140 |
| T01 network requests | 0 |
| T01 monetary budget | USD 0 |
| Paid execution authorized | No |

The upper bound is:

```text
2 source modes × (5 all-five dimensions + 5 focused dimensions)
× (5 extraction calls + 1 synthesis call + at most 1 repair call) = 140
```

No provider or model call is part of the freeze task. Paid execution requires a later explicit
owner review.

## Authorities and execution readiness

The fixed authority is a Mode C local-only metadata-and-hash record. Per-paper licenses remain
unknown. PDF, extracted text, chunks, and indexes must not be redistributed. Their local hashes
bind the audit without adding their content to Git.

The frozen authority remains immutable and records the state at freeze time as
`execution_ready: false`. Evaluation Task 1 subsequently prepared and validated the private
exact-five corpus/index without changing that historical authority. The tracked, content-free
readiness receipt is:

```text
artifacts/evaluation/benchmark-v2-corpus-readiness.json
```

It binds the exact paper order, five PDF hashes, 179 accepted chunks, the 384-dimensional
`IndexFlatIP` artifact, aligned metadata, generated corpus/index manifests, and the local-only
rights posture. The private PDFs, extracted chunks, and index remain under
`data/evaluation/benchmark-v2/` and are excluded from Git.

Recreate the private layout from PDFs already downloaded by the local web application:

```bash
python scripts/prepare_benchmark_corpus.py --from-app-cache
```

If that cache was deleted or does not contain all five exact versions, reacquire the versioned
PDFs from arXiv and rebuild through the accepted parser, chunker, embedding, and index pipeline:

```bash
python scripts/prepare_benchmark_corpus.py --download-arxiv
```

The older owner-provided runtime and ZIP import modes remain available through `--source-root`
and `--source-zip`. Every mode must reproduce the immutable source authority: exact paper IDs,
order, metadata, PDF hashes, and accepted paper/chunk counts. Because the historical receipt did
not pin PyMuPDF or the embedding model revision, parser- and embedding-derived byte identities are
recorded as local materialization facts rather than required historical matches. The tracked
receipt is never overwritten. Validate an already prepared private root without copying or
rebuilding it:

```bash
python scripts/prepare_benchmark_corpus.py --validate-only
```

The `--validate-only` operation performs no network, embedding, retrieval, provider, or model
operation. It validates the retained local manifests, chunks, metadata alignment, FAISS structure,
and source authority. Benchmark execution and paid calls remain separately blocked until owner
authorization.

Evaluation Task 2 is operated through:

```bash
python scripts/run_baseline_benchmark.py preflight \
  --pricing benchmark/baseline_pricing.local.json

python scripts/run_baseline_benchmark.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls
```

The complete procedure, expected counts, resume semantics, and artifact layout are documented in
`docs/evaluation-baseline.md`.

Evaluation Task 3 consumes only a complete twenty-item baseline and computes the pinned secondary
BERTScore metric:

```bash
python scripts/run_bertscore.py preflight
python scripts/run_bertscore.py execute --authorize-model-download
python scripts/run_bertscore.py status
```

The complete Tasks 1–5 procedure is documented in `docs/evaluation-pipeline.md`.


Evaluation Task 5 branches directly from Task 1 and performs no extraction or synthesis provider
calls. Its frozen one-factor-at-a-time plan compares chunk size, overlap, Top-K, and embedding
model over ten audited questions:

```bash
python scripts/run_retrieval_ablation.py preflight
python scripts/run_retrieval_ablation.py execute --authorize-model-downloads
python scripts/run_retrieval_ablation.py status
```

The complete protocol and interpretation limits are documented in
`docs/evaluation-retrieval-ablation.md`.

The replay authority is an offline metadata snapshot. It has the same paper-set ID and paper
order as the fixed authority, requires no network request, and explicitly marks dynamic search
order as non-authoritative. It does not store abstracts or paper text.

## Questions, references, and annotations

`questions_v2.json` contains ten new questions, two per canonical dimension. Every question was
audited against the selected local evidence before model output was viewed. It includes:

- a clear/flagged ambiguity state;
- a hash-bound reference answer;
- full paper-relevance coverage for the five-paper corpus;
- a note for every partially relevant or unjudged label; and
- the five-item pre-output support subset.

These references are bounded course-project evaluation aids, not ground truth or
publication-ready scientific conclusions.

## Identity and file hashes

Normative identities use lowercase SHA-256 over accepted canonical JSON. Suite, protocol,
authority, question-set, and case IDs add explicit `identity_type` and `identity_version`
fields. Reference and metadata-snapshot hashes cover their declared canonical objects. The
question artifact binding also hashes canonical JSON, so Git line-ending conversion cannot
change its identity. Raw tracked-file hashes are reported separately as audit facts.

```text
paper_set_id        2c6413fc968be539206f8be2983e75cf8158bb710677a7348cd0eada180bc550
question_set_id     23850d778387b11bc5ee18b19c04ff0a201eb3cb917d12688193a0408ee01465
protocol_id         e80fe5fffb679f2f8cbd73da1d241dc135056e6dba63af5974a9a961fa849d2e
suite_id            9f003d616556c23b2aab295f5c6247e91f7128506ea57f8e4b539a0d73c98eeb
question canonical  8821473fd4c5db1a033488b9e527b14f46b0cd647e57abce9d2c5e5576bc2d27
questions_v2 raw    01ad4d6588e6655d070ef7e1302e29b47c39b0fce4a5bb8c66b2a6a47ca3e55e
cases_v2 raw        dfaf61a1e520a04b16f40aa82a46c044379cbc5db8df9eba4178f37fd120c5b1
```

Load and validate both artifacts together:

```python
from src.evaluation import BenchmarkSuiteV2

suite = BenchmarkSuiteV2.from_paths(
    "benchmark/cases_v2.json",
    "benchmark/questions_v2.json",
)
```

The loader rejects duplicate or unversioned IDs, unknown fields, changed hashes, invalid
dimensions, mixed authorities, paper-set/order drift, budget drift, post-output subset changes,
private paths, secret-shaped values, and raw paper/provider/model content.

## Evaluation Task 6: selected end-to-end ablation

Task 6 consumes the complete Task 5 retrieval result and deterministically selects the baseline,
the strongest non-baseline configuration, and the weakest remaining configuration. It evaluates
five support questions through retrieval, extraction, and synthesis for 15 model-backed items.

Operate it through:

```bash
python scripts/run_end_to_end_ablation.py preflight \
  --pricing benchmark/baseline_pricing.local.json

python scripts/run_end_to_end_ablation.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls

python scripts/run_end_to_end_ablation.py score \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-model-download
```

See `docs/evaluation-end-to-end-ablation.md` for selection, recovery, and artifact details.
