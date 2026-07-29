# BERTScore Calibration (Task 4.3)

> **Scope:** This document records the small calibration experiment and provisional
> interpretation thresholds. It does not claim that the Sprint 4 evaluation pipeline,
> 20-question benchmark, or ablation study is implemented. See
> [project_status.md](project_status.md) for current status.

## What BERTScore is

BERTScore is a semantic similarity metric that compares generated text (**hypothesis**) with a gold answer (**reference**) using contextual embeddings from transformer models.

Unlike exact-overlap metrics (for example BLEU/ROUGE), BERTScore can better capture paraphrases and meaning-preserving rewording.

## Why BERTScore was chosen

StructLitRAG outputs are expected to contain academic paraphrasing, synthesis, and rephrased explanations. In this setting:

- exact token overlap is often too strict,
- semantic similarity is more informative,
- BERTScore is a practical baseline for early sprint-level quality checks.

## Calibration setup

Calibration notebook: `notebooks/bertscore_calibration.ipynb`

Pinned version for reproducibility: `bert-score==0.3.13`

The notebook defines one reference sentence and three hypothesis cases:

1. **High similarity**: close paraphrase of the reference,
2. **Medium similarity**: related topic but less specific,
3. **Low similarity**: off-topic domain mismatch.

Then it computes Precision, Recall, and F1 in two modes:

```python
from bert_score import score
P_raw, R_raw, F1_raw = score(
    hypotheses,
    references,
    lang="en",
    model_type="roberta-large",
    verbose=True,
    rescale_with_baseline=False,
)
P_rescaled, R_rescaled, F1_rescaled = score(
    hypotheses,
    references,
    lang="en",
    model_type="roberta-large",
    verbose=True,
    rescale_with_baseline=True,
)
```

## Observed local calibration results

### Raw BERTScore (`lang="en"`, `model_type="roberta-large"`, `rescale_with_baseline=False`)

| Case | Precision | Recall | F1 |
|---|---:|---:|---:|
| high_similarity | 0.9243 | 0.9048 | 0.9145 |
| medium_similarity | 0.8722 | 0.8536 | 0.8628 |
| low_similarity | 0.8391 | 0.8357 | 0.8374 |

### Rescaled BERTScore (`rescale_with_baseline=True`)

| Case | Precision | Recall | F1 |
|---|---:|---:|---:|
| high_similarity | 0.5509 | 0.4350 | 0.4931 |
| medium_similarity | 0.2416 | 0.1313 | 0.1872 |
| low_similarity | 0.0449 | 0.0250 | 0.0365 |

These values show the same ranking pattern in both modes, while rescaling widens separation between quality levels.

## Threshold recommendations

Recommended interpretation for StructLitRAG evaluation:

- Raw BERTScore is useful for **relative ranking**, but scores are compressed at a high baseline.
- For Sprint 4 thresholding, prefer **rescaled F1** with this initial calibration:
  - **Good**: `F1 >= 0.45`
  - **Acceptable**: `0.15 <= F1 < 0.45`
  - **Poor**: `F1 < 0.15`

Revisit thresholds after collecting more in-project examples.
These thresholds are bootstrapped from a minimal synthetic set of 1 reference + 3 hypotheses and must be re-estimated on larger in-domain validation data.

## Limitations

- BERTScore measures semantic closeness, not guaranteed factual correctness.
- Hallucinated statements may still score high if wording resembles the reference.
- Threshold sensitivity can change by domain style and reference quality.

## Sprint 4 reuse guideline

In Sprint 4 evaluation, reuse this calibration as follows:

1. Keep the same three quality bands (`Good`, `Acceptable`, `Poor`) as initial gates.
2. Compute both raw and rescaled BERTScore, but use **rescaled F1** for pass/fail thresholding.
3. Flag outputs below `0.15` (rescaled F1) for manual inspection.
4. Pair BERTScore with human review and grounding checks (citations/retrieval evidence).
5. Periodically recalibrate thresholds using new in-domain examples.
