# Evaluation Task 6: selected end-to-end ablations

Task 6 takes the completed retrieval-only Task 5 result and evaluates three configurations through
the complete StructLitRAG path:

```text
validated Task 1 source authority
+ completed Task 5 retrieval comparison
→ select baseline, strongest non-baseline, and weakest non-baseline
→ retrieve evidence
→ run extraction and synthesis
→ retain citations, compliance, usage, latency, and cost
→ compute pinned BERTScore for the generated dimension sections
```

Task 6 does not execute every retrieval configuration end to end. It uses the frozen selection
policy in `benchmark/end_to_end_ablation_v1.json` to limit model-backed execution to three
configurations and five support questions.

## Frozen scope

The plan evaluates:

- the product baseline;
- the strongest non-baseline Task 5 configuration under the frozen lexicographic metric order;
- the weakest remaining Task 5 configuration under the same order;
- five audited support questions, one for each canonical dimension;
- fixed-local source authority only;
- 15 total generation items;
- at most seven provider calls per item and 105 calls overall.

The selection order is:

1. primary-paper recall;
2. nDCG;
3. graded precision;
4. mean reciprocal rank for primary evidence;
5. contextual-paper recall.

The selected configuration identities and Task 5 metrics are written before provider execution to
`end-to-end-selection.json`.

## Prerequisites

Task 6 requires:

1. a valid Task 1 private corpus and index;
2. a complete Task 5 retrieval-only ablation with 80 items;
3. the Anthropic runtime and provider key;
4. a valid local pricing policy.

Tasks 2–4 are not direct input dependencies for Task 6. They remain the frozen baseline and human
evaluation authority used in the final report.

## Preflight

```bash
python scripts/run_end_to_end_ablation.py preflight \
  --pricing benchmark/baseline_pricing.local.json
```

A ready report contains:

```text
question_count: 5
configuration_count: 3
item_count: 15
maximum_logical_provider_calls: 105
api_key_configured: true
execution_ready: true
```

The report also states exactly which Task 5 configurations were selected and why.

## Execute or resume

```bash
python scripts/run_end_to_end_ablation.py execute \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-provider-calls
```

The output is append-only. Completed items are reused on the next invocation. A reservation without
a retained receipt is treated as an unknown execution boundary rather than automatically replayed.

## Diagnose and recover an unknown boundary

```bash
python scripts/run_end_to_end_ablation.py diagnose
```

Automatic recovery is allowed only when no Task 6 item completed. It archives the old directory so
possible provider-charge evidence is preserved:

```bash
python scripts/run_end_to_end_ablation.py recover \
  --acknowledge-possible-charge
```

Then run preflight and execute again.

## Status

```bash
python scripts/run_end_to_end_ablation.py status
```

Generation is complete only when:

```text
generation_completed: true
item_count: 15
configuration_count: 3
```

The generation summary compares each selected configuration using:

- completion rate;
- successful and degraded outcome rates;
- citation-validation rate;
- synthesis-contract compliance rate;
- input and output tokens;
- elapsed milliseconds;
- monetary cost.

## Task 6 BERTScore

After all 15 generation items complete, run the same pinned BERTScore authority used in Task 3.
The first run may download `roberta-large`:

```bash
python scripts/run_end_to_end_ablation.py score \
  --pricing benchmark/baseline_pricing.local.json \
  --authorize-model-download
```

After the model is cached:

```bash
python scripts/run_end_to_end_ablation.py score \
  --pricing benchmark/baseline_pricing.local.json \
  --offline
```

BERTScore is secondary semantic similarity. It does not replace Task 4 citation-support,
grounding, numerical-preservation, or human-rubric judgments.

## Private output

```text
data/evaluation/benchmark-v2-end-to-end-ablation/
├── end-to-end-plan.json
├── end-to-end-selection.json
├── end-to-end-summary.json
├── end-to-end-bertscore-items.json
├── end-to-end-bertscore-summary.json
├── items/
│   ├── reservation-<item>.json
│   ├── receipt-<item>.json
│   ├── terminal-<item>.json
│   └── failure-<item>.json
└── private-workspaces/
```

This directory is private and ignored by Git because receipts and workspaces contain generated
content and paper-derived text.
