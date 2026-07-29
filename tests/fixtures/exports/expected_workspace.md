# StructLitRAG Workspace Report

## 1. Report Identity

- Workspace schema version: 1
- Markdown format version: 1
- Exported at: 2026-07-29T12:00:00Z
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Matrix schema version: 1
- Canonical source: The JSON WorkspaceExport is canonical; this Markdown report is a deterministic derived view.

## 2. Workspace Outcome

**Outcome: PARTIAL**

- Associated run IDs: d7e17af3e496-20260729T100000Z-problem1; 341e6b9b10de-20260729T100001Z-repair01; 341e6b9b10de-20260729T100001Z-dupe002; b8331cc01718-20260729T100002Z-dataset1; faa6acaa4dd3-20260729T100003Z-result01; 3992b5295122-20260729T100004Z-failed01
- Outcome message: Four selected dimensions completed; one dimension remains insufficient.

## 3. Corpus and Index Manifests

### Corpus

- Name: StructLitRAG canonical export fixture
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Schema version: 1
- Created at: 2026-07-29T08:00:00Z
- Paper count: 2
- Chunk count: 2
- Chunk digest: ef5465e6a7c0f85614b11dcdba5cd6921a9e8ceeba179eb7c033cce4d4a281f3
- Parser implementation: pdf-parser-v1
- Parser configuration two\_column: Yes
- Chunking implementation: chunker-v1
- Tokenizer: cl100k\_base
- Chunk size: 512
- Chunk overlap: 64
- Corpus extension chunk\_count: 2
- Corpus extension corpus\_policy\_version: 1
- Corpus extension redistribution\_policy: curated synthetic corpus

### Index

- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Schema version: 1
- Created at: 2026-07-29T08:05:00Z
- Chunk count: 2
- Chunk digest: ef5465e6a7c0f85614b11dcdba5cd6921a9e8ceeba179eb7c033cce4d4a281f3
- Metadata digest: 5555555555555555555555555555555555555555555555555555555555555555
- Embedding provider: local
- Embedding model: sentence-transformers-test
- Embedding revision: fixture-v1
- Vector dimension: 384
- Embeddings normalized: Yes
- Index type: IndexFlatIP
- Metadata schema version: 1
- Index artifact digest: 6666666666666666666666666666666666666666666666666666666666666666
- Metadata artifact digest: 7777777777777777777777777777777777777777777777777777777777777777
- Index extension build\_policy\_version: index-build-v1

## 4. Paper Registry

### Paper 1

- Paper ID: 1809.04281v3
- Title: Synthetic Attention Study
- Authors: A. Smith
- Year: 2018
- Source: arxiv
- Source version: v3
- Acquisition URL: https://arxiv.org/abs/1809.04281v3
- License when known: Unavailable
- Rights status: review-required
- Content digest: 1111111111111111111111111111111111111111111111111111111111111111
- Local PDF digest identity: 8888888888888888888888888888888888888888888888888888888888888888

### Paper 2

- Paper ID: 2002.00741v1
- Title: Synthetic Temporal Study
- Authors: B. Lee
- Year: 2020
- Source version: v1
- Content digest: 2222222222222222222222222222222222222222222222222222222222222222

## 5. Selected Dimension Overview

| Dimension | Selected run ID |
| --- | --- |
| Problem | d7e17af3e496-20260729T100000Z-problem1 |
| Method | 341e6b9b10de-20260729T100001Z-repair01 |
| Dataset | b8331cc01718-20260729T100002Z-dataset1 |
| Results | faa6acaa4dd3-20260729T100003Z-result01 |
| Limitations | **NOT RUN** |

## 6. Per-Dimension Synthesis

### Problem

**State: SUCCESS**

- Selected run ID: d7e17af3e496-20260729T100000Z-problem1
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: None
- Citations validated: Yes
- Validation failures: None
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 2
  - Papers using fallback: 0
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: None
- Synthesis stage: SUCCESS
  - Model: claude-sonnet-test
  - Attempts: 1
  - Repair attempted: No
  - API completed: Yes

Synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

### Method

**State: SUCCESS**

- Selected run ID: 341e6b9b10de-20260729T100001Z-repair01
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: None
- Citations validated: Yes
- Validation failures: None
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 2
  - Papers using fallback: 0
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: None
- Synthesis stage: SUCCESS AFTER REPAIR
  - Model: claude-sonnet-test
  - Attempts: 2
  - Repair attempted: Yes
  - Repair API completed: Yes
  - API completed: Yes
  - Initial validation failures: missing\_terminal\_citation

Synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

### Dataset

**State: PARTIAL**

- Selected run ID: b8331cc01718-20260729T100002Z-dataset1
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: One or more paper summaries used local extraction fallback.
- Citations validated: Yes
- Validation failures: None
- Extraction stage: DEGRADED
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 1
  - Papers using fallback: 1
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: extraction\_failure
- Synthesis stage: SUCCESS
  - Model: claude-sonnet-test
  - Attempts: 1
  - Repair attempted: No
  - API completed: Yes

Synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

### Results

**State: DEGRADED**

- Selected run ID: faa6acaa4dd3-20260729T100003Z-result01
- Generation mode: LOCAL FALLBACK
- Contract compliant: No
- Fallback reason: synthesis\_api\_error
- Warnings: Claude synthesis was unavailable or failed validation; local fallback was returned.
- Citations validated: No
- Validation failures: None
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
- Synthesis stage: API ERROR
  - Model: claude-sonnet-test
  - Attempts: 0
  - Repair attempted: No
  - API completed: No
  - Safe error type: OSError

Synthesis: Local fallback retains the two evidence records \[Smith2018\] \[Lee2020\].

### Limitations

**State: NOT RUN**

- Selected run ID: Unavailable

## 7. Evidence-Derived Literature Matrix

### Matrix Paper 1

- Paper ID: 1809.04281v3
- Title: Synthetic Attention Study

| Dimension | State and fallback | Run identity | Provenance | Extraction summary |
| --- | --- | --- | --- | --- |
| Problem | EVIDENCE; Run: SUCCESS; USABLE EVIDENCE; MODEL SUCCESS; CLAUDE HAIKU; Model: claude-haiku-test | d7e17af3e496-20260729T100000Z-problem1; Logical key: d7e17af3e496c093ffc9788e50533dfa833249b7884b224d40554dfb313655f7; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Smith2018; Render number: 1; 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001 | The paper applies self-attention to sequence modeling. |
| Method | EVIDENCE; Run: SUCCESS; USABLE EVIDENCE; MODEL SUCCESS; CLAUDE HAIKU; Model: claude-haiku-test | 341e6b9b10de-20260729T100001Z-repair01; Logical key: 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Smith2018; Render number: 1; 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001 | The paper applies self-attention to sequence modeling. |
| Dataset | EVIDENCE; Run: PARTIAL; USABLE EVIDENCE; DEGRADED EXTRACTION; LOCAL FALLBACK; Fallback: extraction\_failure | b8331cc01718-20260729T100002Z-dataset1; Logical key: b8331cc01718918b6101ea33066bf633ea7bbdf9b111aa73ca448a17ea665b7c; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Smith2018; Render number: 1; 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001 | Retrieved context records a self-attention mechanism. |
| Results | EVIDENCE; Run: DEGRADED; USABLE EVIDENCE | faa6acaa4dd3-20260729T100003Z-result01; Logical key: faa6acaa4dd35f202952632a85684dbf44e25e29657a459da8a403fa4523afe5; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Smith2018; Render number: 1; 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001 | The paper applies self-attention to sequence modeling. |
| Limitations | NOT RUN | Unavailable | PROVENANCE UNAVAILABLE | Unavailable |

### Matrix Paper 2

- Paper ID: 2002.00741v1
- Title: Synthetic Temporal Study

| Dimension | State and fallback | Run identity | Provenance | Extraction summary |
| --- | --- | --- | --- | --- |
| Problem | EVIDENCE; Run: SUCCESS; USABLE EVIDENCE; MODEL SUCCESS; CLAUDE HAIKU; Model: claude-haiku-test | d7e17af3e496-20260729T100000Z-problem1; Logical key: d7e17af3e496c093ffc9788e50533dfa833249b7884b224d40554dfb313655f7; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Lee2020; Render number: 2; 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001 | The paper introduces a contextual temporal attention module. |
| Method | EVIDENCE; Run: SUCCESS; USABLE EVIDENCE; MODEL SUCCESS; CLAUDE HAIKU; Model: claude-haiku-test | 341e6b9b10de-20260729T100001Z-repair01; Logical key: 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Lee2020; Render number: 2; 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001 | The paper introduces a contextual temporal attention module. |
| Dataset | EVIDENCE; Run: PARTIAL; USABLE EVIDENCE; MODEL SUCCESS; CLAUDE HAIKU; Model: claude-haiku-test | b8331cc01718-20260729T100002Z-dataset1; Logical key: b8331cc01718918b6101ea33066bf633ea7bbdf9b111aa73ca448a17ea665b7c; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Lee2020; Render number: 2; 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001 | The paper introduces a contextual temporal attention module. |
| Results | EVIDENCE UNAVAILABLE; Run: DEGRADED; EVIDENCE UNAVAILABLE | faa6acaa4dd3-20260729T100003Z-result01; Logical key: faa6acaa4dd35f202952632a85684dbf44e25e29657a459da8a403fa4523afe5; Topic: deterministic attention | PROVENANCE AVAILABLE; Grounding key: Lee2020; Render number: 2; 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001 | Unavailable |
| Limitations | NOT RUN | Unavailable | PROVENANCE UNAVAILABLE | Unavailable |

## 8. Evidence and Provenance Details

### Analysis Run 1

- Run ID: d7e17af3e496-20260729T100000Z-problem1
- Logical run key: d7e17af3e496c093ffc9788e50533dfa833249b7884b224d40554dfb313655f7
- Matrix role: SELECTED
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Problem
- Run status: SUCCESS
- Request ID: b1d999ab72c708da5c580c9eb50dfd6bee4104244a9af16d875741a8fe649074
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:00Z
- Completed at: 2026-07-29T10:01:00Z
- Latency milliseconds: 3000
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: None
- Citations validated: Yes
- Validation failures: None
- Paper count: 2
- Observed word count: 156
- Observed sentence count: 4
- Observed citations: \[Smith2018\]; \[Lee2020\]
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 101
- Usage output\_tokens: 51
- Citation identities:
  - Paper 1809.04281v3; grounding key Smith2018; render number 1
  - Paper 2002.00741v1; grounding key Lee2020; render number 2
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 2
  - Papers using fallback: 0
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: None
- Synthesis stage: SUCCESS
  - Model: claude-sonnet-test
  - Attempts: 1
  - Repair attempted: No
  - API completed: Yes
- Final synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

#### Retrieval Snapshot

##### Retrieval Record 1

- Retrieval reference: retrieval:0001:1809.04281v3:0001
- Paper ID: 1809.04281v3
- Source chunk ID: 1809.04281v3:0001
- Retrieval score: 0.91
- Text reference: chunk:1809.04281v3:0001
- Stored character offset: 120

##### Retrieval Record 2

- Retrieval reference: retrieval:0002:2002.00741v1:0001
- Paper ID: 2002.00741v1
- Source chunk ID: 2002.00741v1:0001
- Retrieval score: 0.82
- Text reference: chunk:2002.00741v1:0001
- Stored character offset: Unavailable

#### Per-Paper Extraction Records

##### Extraction Record 1

- Paper ID: 1809.04281v3
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Smith2018
- Source-reference pairs: 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001
- Extraction summary: The paper applies self-attention to sequence modeling.

##### Extraction Record 2

- Paper ID: 2002.00741v1
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Lee2020
- Source-reference pairs: 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001
- Extraction summary: The paper introduces a contextual temporal attention module.

### Analysis Run 2

- Run ID: 341e6b9b10de-20260729T100001Z-dupe002
- Logical run key: 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df
- Matrix role: ALTERNATIVE
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Method
- Run status: SUCCESS
- Request ID: 01a3e550ea0d1c3756608d7f5ecf5d440fbd634ab2c9014834c6ae44079788bd
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:01Z
- Completed at: 2026-07-29T10:01:01Z
- Latency milliseconds: 3001
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: None
- Citations validated: Yes
- Validation failures: None
- Paper count: 2
- Observed word count: 156
- Observed sentence count: 4
- Observed citations: \[Smith2018\]; \[Lee2020\]
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 102
- Usage output\_tokens: 51
- Citation identities:
  - Paper 1809.04281v3; grounding key Smith2018; render number 1
  - Paper 2002.00741v1; grounding key Lee2020; render number 2
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 2
  - Papers using fallback: 0
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: None
- Synthesis stage: SUCCESS
  - Model: claude-sonnet-test
  - Attempts: 1
  - Repair attempted: No
  - API completed: Yes
- Final synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

#### Retrieval Snapshot

##### Retrieval Record 1

- Retrieval reference: retrieval:0001:1809.04281v3:0001
- Paper ID: 1809.04281v3
- Source chunk ID: 1809.04281v3:0001
- Retrieval score: 0.91
- Text reference: chunk:1809.04281v3:0001
- Stored character offset: 120

##### Retrieval Record 2

- Retrieval reference: retrieval:0002:2002.00741v1:0001
- Paper ID: 2002.00741v1
- Source chunk ID: 2002.00741v1:0001
- Retrieval score: 0.82
- Text reference: chunk:2002.00741v1:0001
- Stored character offset: Unavailable

#### Per-Paper Extraction Records

##### Extraction Record 1

- Paper ID: 1809.04281v3
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Smith2018
- Source-reference pairs: 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001
- Extraction summary: The paper applies self-attention to sequence modeling.

##### Extraction Record 2

- Paper ID: 2002.00741v1
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Lee2020
- Source-reference pairs: 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001
- Extraction summary: The paper introduces a contextual temporal attention module.

### Analysis Run 3

- Run ID: 341e6b9b10de-20260729T100001Z-repair01
- Logical run key: 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df
- Matrix role: SELECTED
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Method
- Run status: SUCCESS
- Request ID: 01a3e550ea0d1c3756608d7f5ecf5d440fbd634ab2c9014834c6ae44079788bd
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:01Z
- Completed at: 2026-07-29T10:01:01Z
- Latency milliseconds: 3001
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: None
- Citations validated: Yes
- Validation failures: None
- Paper count: 2
- Observed word count: 156
- Observed sentence count: 4
- Observed citations: \[Smith2018\]; \[Lee2020\]
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 102
- Usage output\_tokens: 51
- Citation identities:
  - Paper 1809.04281v3; grounding key Smith2018; render number 1
  - Paper 2002.00741v1; grounding key Lee2020; render number 2
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 2
  - Papers using fallback: 0
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: None
- Synthesis stage: SUCCESS AFTER REPAIR
  - Model: claude-sonnet-test
  - Attempts: 2
  - Repair attempted: Yes
  - Repair API completed: Yes
  - API completed: Yes
  - Initial validation failures: missing\_terminal\_citation
- Final synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

#### Retrieval Snapshot

##### Retrieval Record 1

- Retrieval reference: retrieval:0001:1809.04281v3:0001
- Paper ID: 1809.04281v3
- Source chunk ID: 1809.04281v3:0001
- Retrieval score: 0.91
- Text reference: chunk:1809.04281v3:0001
- Stored character offset: 120

##### Retrieval Record 2

- Retrieval reference: retrieval:0002:2002.00741v1:0001
- Paper ID: 2002.00741v1
- Source chunk ID: 2002.00741v1:0001
- Retrieval score: 0.82
- Text reference: chunk:2002.00741v1:0001
- Stored character offset: Unavailable

#### Per-Paper Extraction Records

##### Extraction Record 1

- Paper ID: 1809.04281v3
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Smith2018
- Source-reference pairs: 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001
- Extraction summary: The paper applies self-attention to sequence modeling.

##### Extraction Record 2

- Paper ID: 2002.00741v1
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Lee2020
- Source-reference pairs: 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001
- Extraction summary: The paper introduces a contextual temporal attention module.

### Analysis Run 4

- Run ID: b8331cc01718-20260729T100002Z-dataset1
- Logical run key: b8331cc01718918b6101ea33066bf633ea7bbdf9b111aa73ca448a17ea665b7c
- Matrix role: SELECTED
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Dataset
- Run status: PARTIAL
- Request ID: b11c734c857694f25e21715f5d03a33b7d56cde5990b4b3ac46acb14b2a31d0e
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:02Z
- Completed at: 2026-07-29T10:01:02Z
- Latency milliseconds: 3002
- Generation mode: CLAUDE SONNET
- Contract compliant: Yes
- Fallback reason: Unavailable
- Warnings: One or more paper summaries used local extraction fallback.
- Citations validated: Yes
- Validation failures: None
- Paper count: 2
- Observed word count: 155
- Observed sentence count: 4
- Observed citations: \[Smith2018\]; \[Lee2020\]
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 103
- Usage output\_tokens: 51
- Citation identities:
  - Paper 1809.04281v3; grounding key Smith2018; render number 1
  - Paper 2002.00741v1; grounding key Lee2020; render number 2
- Extraction stage: DEGRADED
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers completed by model: 1
  - Papers using fallback: 1
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
  - Fallback reasons: extraction\_failure
- Synthesis stage: SUCCESS
  - Model: claude-sonnet-test
  - Attempts: 1
  - Repair attempted: No
  - API completed: Yes
- Final synthesis: Both synthetic records report explicit attention mechanisms \[Smith2018\] \[Lee2020\].

#### Retrieval Snapshot

##### Retrieval Record 1

- Retrieval reference: retrieval:0001:1809.04281v3:0001
- Paper ID: 1809.04281v3
- Source chunk ID: 1809.04281v3:0001
- Retrieval score: 0.91
- Text reference: chunk:1809.04281v3:0001
- Stored character offset: 120

##### Retrieval Record 2

- Retrieval reference: retrieval:0002:2002.00741v1:0001
- Paper ID: 2002.00741v1
- Source chunk ID: 2002.00741v1:0001
- Retrieval score: 0.82
- Text reference: chunk:2002.00741v1:0001
- Stored character offset: Unavailable

#### Per-Paper Extraction Records

##### Extraction Record 1

- Paper ID: 1809.04281v3
- Evidence status: USABLE EVIDENCE
- Extraction status: DEGRADED EXTRACTION
- Generation mode: LOCAL FALLBACK
- Extraction model: Unavailable
- Fallback reason: extraction\_failure
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Smith2018
- Source-reference pairs: 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001
- Extraction summary: Retrieved context records a self-attention mechanism.

##### Extraction Record 2

- Paper ID: 2002.00741v1
- Evidence status: USABLE EVIDENCE
- Extraction status: MODEL SUCCESS
- Generation mode: CLAUDE HAIKU
- Extraction model: claude-haiku-test
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Lee2020
- Source-reference pairs: 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001
- Extraction summary: The paper introduces a contextual temporal attention module.

### Analysis Run 5

- Run ID: faa6acaa4dd3-20260729T100003Z-result01
- Logical run key: faa6acaa4dd35f202952632a85684dbf44e25e29657a459da8a403fa4523afe5
- Matrix role: SELECTED
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Results
- Run status: DEGRADED
- Request ID: fd6ed168cfbea3b0fb318ecfb624851f4ea5a26dff3ab70de25d813cd3875f5d
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:03Z
- Completed at: 2026-07-29T10:01:03Z
- Latency milliseconds: 3003
- Generation mode: LOCAL FALLBACK
- Contract compliant: No
- Fallback reason: synthesis\_api\_error
- Warnings: Claude synthesis was unavailable or failed validation; local fallback was returned.
- Citations validated: No
- Validation failures: None
- Paper count: 2
- Observed word count: 0
- Observed sentence count: 0
- Observed citations: None
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 104
- Usage output\_tokens: 51
- Citation identities:
  - Paper 1809.04281v3; grounding key Smith2018; render number 1
  - Paper 2002.00741v1; grounding key Lee2020; render number 2
- Extraction stage: SUCCESS
  - Model: claude-haiku-test
  - Papers total: 2
  - Papers with usable evidence: 2
  - Papers with unavailable evidence: 0
- Synthesis stage: API ERROR
  - Model: claude-sonnet-test
  - Attempts: 0
  - Repair attempted: No
  - API completed: No
  - Safe error type: OSError
- Final synthesis: Local fallback retains the two evidence records \[Smith2018\] \[Lee2020\].

#### Retrieval Snapshot

##### Retrieval Record 1

- Retrieval reference: retrieval:0001:1809.04281v3:0001
- Paper ID: 1809.04281v3
- Source chunk ID: 1809.04281v3:0001
- Retrieval score: 0.91
- Text reference: chunk:1809.04281v3:0001
- Stored character offset: 120

##### Retrieval Record 2

- Retrieval reference: retrieval:0002:2002.00741v1:0001
- Paper ID: 2002.00741v1
- Source chunk ID: 2002.00741v1:0001
- Retrieval score: 0.82
- Text reference: chunk:2002.00741v1:0001
- Stored character offset: Unavailable

#### Per-Paper Extraction Records

##### Extraction Record 1

- Paper ID: 1809.04281v3
- Evidence status: USABLE EVIDENCE
- Extraction status: Unavailable
- Generation mode: Unavailable
- Extraction model: Unavailable
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Smith2018
- Source-reference pairs: 1809.04281v3:0001 ↔ retrieval:0001:1809.04281v3:0001
- Extraction summary: The paper applies self-attention to sequence modeling.

##### Extraction Record 2

- Paper ID: 2002.00741v1
- Evidence status: EVIDENCE UNAVAILABLE
- Extraction status: Unavailable
- Generation mode: Unavailable
- Extraction model: Unavailable
- Fallback reason: Unavailable
- Provenance status: PROVENANCE AVAILABLE
- Grounding key: Lee2020
- Source-reference pairs: 2002.00741v1:0001 ↔ retrieval:0002:2002.00741v1:0001
- Extraction summary: Insufficient evidence.

### Analysis Run 6

- Run ID: 3992b5295122-20260729T100004Z-failed01
- Logical run key: 3992b529512200f3ac1116be461f6009d70366695b728493d6296b205439f876
- Matrix role: ALTERNATIVE
- Corpus ID: 9e0a6894ecd5b66d4f75ea213af39dac8a4d83749e3961f341d1cf016466b107
- Index ID: e71fe989cc991c41171f01e89c55248d3616f50815b2b5f1921673aa6c339555
- Topic: deterministic attention
- Dimension: Limitations
- Run status: FAILED
- Request ID: c4d4402f188deeca05ae66df539b712117d3728fead85c8441c616a4f532ca58
- Top K: 5
- Search K: 50
- Retrieval policy version: dimension-retrieval-v1
- Extraction policy version: haiku-extraction-v1
- Synthesis policy version: sonnet-synthesis-v1
- Software commit: 34e0db307787f07ab9954478b6f4d5efd8c1963c
- Haiku model: claude-haiku-test
- Haiku revision: 2026-01-01
- Sonnet model: claude-sonnet-test
- Sonnet revision: 2026-01-02
- Client-policy ID: cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
- Started at: 2026-07-29T10:00:04Z
- Completed at: 2026-07-29T10:01:04Z
- Latency milliseconds: 3004
- Generation mode: NOT PERFORMED
- Contract compliant: No
- Fallback reason: insufficient\_context
- Warnings: No relevant paper summaries were available for synthesis.
- Citations validated: No
- Validation failures: insufficient\_cross\_paper\_evidence
- Paper count: 0
- Observed word count: 0
- Observed sentence count: 0
- Observed citations: None
- Unknown citations: None
- Citation validation detail missing\_terminal\_citation\_indexes: None
- Citation validation detail sentences: None
- Prompt hash extraction: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
- Prompt hash repair: ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
- Prompt hash synthesis: eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
- Prompt version extraction: extraction-v1
- Prompt version repair: repair-v1
- Prompt version synthesis: synthesis-v1
- Usage cost\_units: 0.125
- Usage input\_tokens: 105
- Usage output\_tokens: 51
- Citation identities: None
- Extraction stage: NOT RUN
  - Model: claude-haiku-test
  - Papers total: 0
  - Papers with usable evidence: 0
  - Papers with unavailable evidence: 0
- Synthesis stage: NOT RUN
  - Model: claude-sonnet-test
  - Attempts: 0
  - Repair attempted: No
  - API completed: No
- Final synthesis: Insufficient context for this dimension.

#### Retrieval Snapshot

No retrieval records.

#### Per-Paper Extraction Records

No extraction records.

## 9. Complete Analysis-Run Inventory

| Run ID | Logical run key | Topic | Dimension | State | Matrix role |
| --- | --- | --- | --- | --- | --- |
| d7e17af3e496-20260729T100000Z-problem1 | d7e17af3e496c093ffc9788e50533dfa833249b7884b224d40554dfb313655f7 | deterministic attention | Problem | SUCCESS | SELECTED |
| 341e6b9b10de-20260729T100001Z-dupe002 | 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df | deterministic attention | Method | SUCCESS | ALTERNATIVE |
| 341e6b9b10de-20260729T100001Z-repair01 | 341e6b9b10def48a93432129c32494d0319a3c06c1f8b241438071fc9a6329df | deterministic attention | Method | SUCCESS | SELECTED |
| b8331cc01718-20260729T100002Z-dataset1 | b8331cc01718918b6101ea33066bf633ea7bbdf9b111aa73ca448a17ea665b7c | deterministic attention | Dataset | PARTIAL | SELECTED |
| faa6acaa4dd3-20260729T100003Z-result01 | faa6acaa4dd35f202952632a85684dbf44e25e29657a459da8a403fa4523afe5 | deterministic attention | Results | DEGRADED | SELECTED |
| 3992b5295122-20260729T100004Z-failed01 | 3992b529512200f3ac1116be461f6009d70366695b728493d6296b205439f876 | deterministic attention | Limitations | FAILED | ALTERNATIVE |

## 10. Report Limitations

- This Markdown report is derived from the canonical JSON WorkspaceExport.
- Provenance demonstrates evidence-set derivation, not claim-level entailment.
- Retrieval scores are retrieval scores only; they are not confidence, support, factuality, or correctness scores.
- No page number is shown unless it is explicitly stored in the canonical export.
- Source PDFs and full source chunk text are not embedded.
- Missing, unavailable, partial, degraded, failed, fallback, not-run, and structural states are retained.
- Absent DOI, venue, and publication metadata is not inferred.
- BibTeX and citation-style rendering are outside this report format.
