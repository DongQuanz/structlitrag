# Evaluation Task 7 — comparison tables and consolidated report

Task 7 is a deterministic reporting step. It performs no PDF download, embedding, retrieval,
provider call, generation, or BERTScore model execution. It consumes only completed retained
artifacts from Tasks 1-6.

## Required completed inputs

| Task | Required retained authority |
|---|---|
| 1 | Valid exact-five local corpus and index |
| 2 | 20 completed frozen baseline terminal records |
| 3 | 20-item BERTScore summary and manifest |
| 4 | Completed manual-audit decisions and summary |
| 5 | 80-item retrieval-only ablation summary and manifest |
| 6 | 15 completed end-to-end items and Task 6 BERTScore |

Task 7 refuses to generate a final report when any earlier task is incomplete. It does not fill
missing metrics, infer human judgments, or create synthetic benchmark results.

## Preflight

```bash
python scripts/run_evaluation_report.py preflight
```

A complete pipeline reports:

```text
execution_ready: true

tasks:
  task_1: true
  task_2: true
  task_3: true
  task_4: true
  task_5: true
  task_6: true
```

## Generate

```bash
python scripts/run_evaluation_report.py generate
```

## Status

```bash
python scripts/run_evaluation_report.py status
```

## Output

The default output directory is:

```text
data/evaluation/benchmark-v2-report/
```

It contains:

```text
pipeline-status.csv
baseline-comparison.csv
bertscore-comparison.csv
manual-audit-comparison.csv
retrieval-ablation-comparison.csv
end-to-end-ablation-comparison.csv
comparison-tables.md
evaluation-report.md
evaluation-report.json
evaluation-report-manifest.json
```

The report manifest binds the generated report to:

- the current Git commit;
- Task 1 readiness identity;
- Task 2 baseline plan;
- Task 3 BERTScore evaluation identity;
- Task 4 blinded mapping authority;
- Task 5 retrieval plan;
- Task 6 end-to-end plan;
- SHA-256 hashes for every generated Task 7 artifact.

## Interpretation limits

The generated report deliberately preserves these boundaries:

- BERTScore is secondary semantic similarity, not factual correctness.
- Manual judgments apply only to the frozen audited units.
- Task 5 uses paper-level relevance authority, not independent chunk-level labels.
- Task 6 compares three selected configurations, not the complete configuration space.
- The five-paper corpus supports controlled evaluation, not broad-domain generalization.
