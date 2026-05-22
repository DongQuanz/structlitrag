## Sprint 2 R3 Prompt Refinement — Final v8 Validation Report

### Dataset and run scope

- Dataset: 5 real arXiv papers
- Chunking output: 179 chunks
- Retrieval output: 5 chunks from 3 papers
- Topic: `attention mechanism transformer`
- Dimension: `Method`
- Models used per sprint requirement: Claude Haiku (extraction), Claude Sonnet (synthesis)

### Requirement checklist

- Haiku extraction works with real papers: **PASS**
- Sonnet synthesis works with real papers: **PASS**
- >=3 prompt iterations recorded: **PASS** (8 iterations)
- Hallucination/citation checks performed: **PASS**
- Citation format correctness: **PASS** for iteration 8 final
- Cost estimate vs target: **NOT MET** (based on official rounded CSV deltas)

### Iteration summary

| Iteration | Key observations | Decision reason |
|---|---|---|
| 1 (baseline) | Headings observed in Haiku/Sonnet; Sonnet heading present; 242 words; terminal citation failures. | Remove Markdown and tighten citation placement constraints. |
| 2 (no Markdown) | No heading; 212 words; terminal citation failures `[False, True, True, True, False]`. | Enforce sentence-final citation behavior. |
| 3 (sentence-final instruction) | No heading; 186 words; terminal failures `[False, True, True, True, True, False]`. | Remove uncited opening/closing framing sentences. |
| 4 (compact summaries) | No heading; 184 words; terminal failures `[False, True, True, True, True]`. | Force no uncited overview sentence. |
| 5 (strict separate brackets) | No heading; 190 words; invalid citations none; grouped citations none; terminal citation failures. | Final sentence still not terminal-cited. |
| 6 (cost-control) | No heading; 181 words; invalid/grouped none; terminal failures `[False, True, True, True, True]`. | Cost-control did not solve citation framing and yielded less precise method summary. |
| 7 (no-uncited-framing) | No heading; 171 words; invalid/grouped none; terminal `[True, True, True, False]`. | Final comparison sentence still failed terminal citation. |
| 8 (final) | No heading; 169 words; 4 sentences; invalid citations none; grouped citations none; terminal `[True, True, True, True]`. | **ACCEPTED** |

### Final accepted synthesis (iteration 8)

Applicability note: runtime synthesis templates enforce the same strict citation and terminal-citation rules in a general-purpose form, without hardcoding paper names or fixed citation keys.

"PersAM integrates pathological images and clinical records through a Transformer-based architecture, computing personalized attention guided by patient-specific clinical factors to support weakly supervised attention region estimation for cancer subtype classification from whole slide images [Takagi2022]. DiNA extends Neighborhood Attention by expanding local neighborhoods into dilated sparse regions, preserving linear complexity while enabling exponentially growing receptive fields that capture long-range dependencies across the global context [Hassani2022]. The mask-attention-free transformer for 3D instance segmentation employs learnable content and position queries iteratively refined through decoder layers, where Fourier position encoding guides cross-attention and content queries aggregate global features, eliminating the need for mask attention to improve instance recall [Lai2023]. While PersAM tailors attention to individual patient records for medical image analysis, DiNA restructures neighborhood attention spatially to balance local and global information, and the mask-attention-free transformer replaces mask-based attention with query-driven refinement for 3D instance segmentation, demonstrating that attention mechanisms can be adapted across domains through distinct architectural strategies [Takagi2022] [Hassani2022] [Lai2023]"

### Official CSV cost check

- CSV sequence used: baseline plus files `(1)` through `(8)`
- Baseline total: **$0.09**
- After iteration 8 total: **$0.16**
- Overall delta across 8 runs: **$0.07**

Per-iteration rounded deltas (official CSV):

- Iteration 1: **$0.01**
- Iteration 2: **$0.00**
- Iteration 3: **$0.02**
- Iteration 4: **$0.01**
- Iteration 5: **$0.00**
- Iteration 6: **$0.03**
- Iteration 7: **$0.00**
- Iteration 8: **$0.00**

Note: CSV exports are rounded to cents per row, so per-iteration deltas are official but coarse. The target of approximately **$0.03** for all 5 dimensions is not met under observed iteration work and prior one-dimension estimates.

### Reviewer follow-up updates

- Runtime Haiku extraction prompt is now dimension-aware for all Sprint 2 dimensions via explicit extraction guides, and injects the selected guide per requested dimension.
- Runtime synthesis compliance validation now enforces single-paragraph output, rejects bullets/numbered lists, and enforces 150-200 words in addition to existing citation checks.
- Fallback synthesis now preserves source summary punctuation (including decimals and abbreviations) without punctuation-rewriting transforms.
