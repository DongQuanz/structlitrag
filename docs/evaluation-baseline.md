# Frozen baseline benchmark execution

This workflow executes Evaluation Task 2 against the exact benchmark-v2 authority. It is
separate from the public Gradio application and writes only to the private `data/evaluation/`
area.

## What the baseline contains

The frozen plan contains:

- 5 exact arXiv paper versions;
- 6 logical review cases;
- 2 source authorities per case (`fixed_local` and offline `arxiv_replay`);
- 12 source runs;
- 20 dimension runs;
- at most 7 provider calls per dimension;
- at most 140 provider calls for the complete plan.

The two source authorities use the same validated local paper content and index. The replay
source changes the selection authority, not the paper text, and performs no live arXiv search.

## 1. Install the complete runtime

Use the project environment, not the system Python:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Verify the four operational packages:

```bash
python - <<'PY'
import anthropic
import faiss
import sentence_transformers
import tiktoken
print("runtime dependencies: ready")
PY
```

## 2. Restore or validate Evaluation Task 1

The distributable ZIP does not contain the private PDFs, chunks, or FAISS index. Rebuild from
the local application's PDF cache when it contains all five exact versions:

```bash
python scripts/prepare_benchmark_corpus.py --from-app-cache
```

After deleting the cache, reacquire the exact versioned PDFs from arXiv and rebuild locally:

```bash
python scripts/prepare_benchmark_corpus.py --download-arxiv
```

The owner-provided `--source-root` and `--source-zip` import modes remain supported. Then validate
without copying or rebuilding:

```bash
python scripts/prepare_benchmark_corpus.py --validate-only
```

Expected summary:

```text
paper_count: 5
chunk_count: 179
execution_ready: true
tracked_authority.frozen_source_pdf_match: true
tracked_authority.local_corpus_valid: true
tracked_authority.local_index_valid: true
```

The local `corpus_id`, `index_id`, and `readiness_id` can differ from the historical receipt.
That receipt did not pin the PyMuPDF package version or the embedding model revision. The command
therefore treats exact paper IDs, order, metadata, PDF hashes, paper/chunk counts, local chunk
schema, index structure, and index-to-chunk alignment as mandatory, while recording parser- and
embedding-derived byte drift in `authority-comparison.json`. Every Task 2 manifest binds the
validated local identities actually used for execution.

## 3. Freeze a conservative pricing policy

The runner requires a local pricing policy so cost accounting is reproducible. Do not commit
provider credentials or a mutable pricing URL.

Copy the template:

```bash
cp benchmark/baseline_pricing.example.json benchmark/baseline_pricing.local.json
```

The frozen runner uses Claude Haiku 4.5 for extraction and Claude Sonnet 4.6 for synthesis and
repair. Use one conservative shared ceiling in dollars per one million tokens:

```json
{
  "currency": "USD",
  "unit_tokens": 1000000,
  "input_rate": "3",
  "output_rate": "15"
}
```

Do not enter `2000` and `6000`. With `unit_tokens` set to one million, those values mean $2,000 and
$6,000 per million tokens rather than $2 and $6. The loader rejects implausibly large values before
any provider call. The local file should remain untracked.

## 4. Configure the provider key

```bash
export ANTHROPIC_API_KEY='your-key-in-the-shell-only'
```

Do not add the key to `.env`, Git, command history, or benchmark artifacts.

## 5. Run the no-call preflight

```bash
python scripts/run_baseline_benchmark.py preflight \
  --pricing benchmark/baseline_pricing.local.json
```

Expected authoritative counts:

```text
manifest_count: 12
scheduled_dimension_count: 20
source_run_count: 12
private_corpus_valid: true
execution_ready: true
```

If `execution_ready` is false, inspect the `dependencies` and `api_key_configured` fields. The
preflight performs no provider call.

## 6. Execute or resume the complete baseline

Provider execution is blocked unless the explicit authorization flag is supplied:

```bash
python scripts/run_baseline_benchmark.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls
```

The runner is append-only and resumable. Re-run the exact same command after a process
interruption. It will not redeliver completed items. If a provider-backed result receipt is already
present but its evidence/terminal projection is missing, finalize it without provider calls first:

```bash
python scripts/run_baseline_benchmark.py reconcile \
  --pricing benchmark/baseline_pricing.local.json
```

If the runner instead finds a reservation without a retained result, it stops conservatively
instead of guessing whether the provider call occurred.

Default private output:

```text
data/evaluation/benchmark-v2-baseline/
├── runner-plan.json
├── runner-manifest-<item>.json
├── runner-reservation-<item>.json
├── runner-result-<item>.json
├── runner-analysis-<item>.json
├── runner-evidence-<item>.json
├── runner-terminal-<item>.json
└── runner-inventory.json
```

## 7. Inspect status

```bash
python scripts/run_baseline_benchmark.py status \
  --pricing benchmark/baseline_pricing.local.json
```

A completed baseline reports:

```text
item_count: 20
status_counts.completed: 20
completed: true
```

Any of these statuses require review:

- `failed` — no operational usage was reserved;
- `usage_unavailable` — output exists but accounting is incomplete;
- `budget_stopped` — the conservative budget prevented a call;
- `stopped_unknown_execution` — reservation exists without a retained result;
- `not_executed` — a prior stop boundary prevented the remaining item.

## 8. Diagnose and recover a zero-completion stopped run

For a result such as:

```text
stopped_unknown_execution: 1
not_executed: 19
completed: false
```

inspect the first blocking item and retained exception type:

```bash
python scripts/run_baseline_benchmark.py diagnose
```

The reservation may correspond to a provider call, so the runner does not replay it automatically.
When the diagnosis reports `recoverable_without_completed_item_replay: true`, preserve the old
attempt in a timestamped quarantine directory:

```bash
python scripts/run_baseline_benchmark.py recover \
  --acknowledge-possible-charge
```

Then correct the pricing file, rerun preflight, and execute again. The recovery command refuses to
automatically reset a run that already contains completed items.

A v13 run can stop at this boundary after a successful provider response with:

```text
floating-point values are forbidden at $.result.analysis_runs[0].retrieval_snapshot[0].score
```

That was a local receipt-retention defect, not a retrieval or provider failure. The corrected runner
stores the validated application result as an application-JSON envelope inside the stricter
evaluation receipt, so retrieval similarity floats no longer cross the evaluation canonicalizer.
An existing v13 reservation must still be quarantined with the recovery command before rerunning,
because the original provider call may have been charged.

A v14 run may also stop while projecting a retained result with:

```text
authoritative unavailable evidence contradicts extraction status
```

That state occurs when the extraction model completed successfully and returned the explicit
`N/A` sentinel for one retrieved paper. Model-call completion and evidence availability are
separate authorities. The corrected evaluator projects that paper as `unavailable`, retains the
successful provider completion in the AnalysisRun, and classifies the dimension from the remaining
usable papers. Use `reconcile` to finalize the already-retained result without repeating its calls,
then continue with `execute`.

When a retained baseline plan was created on an ancestor commit, the corrected runner preserves
that accepted commit automatically only when every intervening change is confined to evaluation,
tests, scripts, or documentation. Any generation-affecting source change still blocks resume.

## 9. Verify retained artifacts

```bash
python -m pytest -q \
  tests/test_benchmark_cases_v2.py \
  tests/test_benchmark_corpus_readiness.py \
  tests/test_evaluation_manifest.py \
  tests/test_evaluation_runner.py \
  tests/test_baseline_benchmark.py

python scripts/check_artifacts.py
```

The private output is intentionally excluded from Git. Only content-free summaries should later
be promoted into `artifacts/evaluation/` after owner review.
