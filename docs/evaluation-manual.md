# Evaluation Task 4 — blinded manual audits

Task 4 consumes the completed 20-item Task 2 baseline and the exact private Task 1 chunks. It
creates four kinds of human judgment:

| Audit | Unit | Pass means |
| --- | --- | --- |
| Citation support | one cited sentence × one cited paper | the cited paper evidence supports the sentence |
| Grounding | one citation-bearing sentence | the complete sentence is supported by its cited retrieved chunks |
| Numerical preservation | one citation-bearing sentence containing a numeric claim | every reported number, unit, direction, and comparison agrees with the evidence |
| Human rubric | one generated dimension section × three criteria | the section is coherent, genuinely comparative, and useful for academic writing |

The implementation never generates judgments automatically. It prepares blinded units, presents
the candidate and retained evidence, records the annotator's decision, and aggregates explicit
judged and unjudged denominators.

## Private outputs

All Task 4 files remain under the ignored directory:

```text
data/evaluation/benchmark-v2-manual/
├── audit-seed.private.txt
├── audit-mapping.private.json
├── audit-worksheet.private.json
├── audit-decisions.private.json
├── manual-audit-records.json
├── manual-audit-summary.json
├── manual-audit-summary.csv
└── manual-audit-criteria.csv
```

The worksheet and mapping contain generated text and source chunks, so they must not be committed
or redistributed.

## 1. Preflight

Task 1 and Task 2 must already be complete:

```bash
python scripts/run_manual_audits.py preflight
```

Required conditions:

```text
baseline_complete: true
evidence_complete: true
private_corpus_valid: true
execution_ready: true
```

The preflight also reports the exact number of citation-support, grounding, numerical, and
human-rubric units created from the completed baseline.

## 2. Prepare the blinded worksheet

Choose a stable local annotator label. It should identify the reviewer without exposing a path,
email address, or secret:

```bash
python scripts/run_manual_audits.py prepare \
  --annotator-id reviewer-01
```

A 256-bit private randomization seed is generated and retained locally. To reproduce the same
blind ordering deliberately, supply the saved hexadecimal seed:

```bash
python scripts/run_manual_audits.py prepare \
  --annotator-id reviewer-01 \
  --seed "$(cat data/evaluation/benchmark-v2-manual/audit-seed.private.txt)"
```

Preparing again replaces the private worksheet and resets its decisions. Do not rerun `prepare`
after annotation has begun unless that reset is intentional.

## 3. Review the units

Start an interactive terminal review session:

```bash
python scripts/run_manual_audits.py review
```

Limit one session to a manageable number of pending units:

```bash
python scripts/run_manual_audits.py review --limit 20
```

For citation support, grounding, and numerical preservation:

```text
p = pass
f = fail
u = unjudged, with a stable reason code
q = stop and retain progress
```

For human-rubric items:

```text
s = strong
a = adequate
w = weak
u = unjudged
q = stop and retain progress
```

The mapping back to case and source mode remains in the private mapping file and is not displayed
during review.

## 4. Inspect progress

```bash
python scripts/run_manual_audits.py status
```

The command reports totals and decided counts by audit kind. Review is complete only when:

```text
pending_count: 0
completed: true
```

## 5. Aggregate the judgments

```bash
python scripts/run_manual_audits.py summarize
```

The summary records, for every audit kind and every criterion:

```text
passed
failed
judged_denominator
unjudged
total
pass_rate
```

An unjudged item is never silently removed from the total. The generated `ManualAuditRecord`
objects remain blinded and bind every judgment to the private mapping authority hash.

## Interpretation

- Citation support measures whether the cited paper supports a claim.
- Grounding measures whether the generated claim is traceable to the retrieved evidence actually
  used by the run.
- Numerical preservation measures whether values, units, signs, ranges, and comparison directions
  survive generation correctly.
- Human rubric measures writing quality and comparative usefulness.

These audits complement BERTScore. BERTScore can show semantic similarity to a reference answer,
but it cannot establish citation correctness, evidence grounding, or numerical fidelity.
