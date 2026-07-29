<div align="center">

# StructLitRAG

**Dimension-Aware Retrieval-Augmented Generation for Academic Literature Synthesis**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Streamlit](https://img.shields.io/badge/streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-orange.svg)](https://github.com/facebookresearch/faiss)
[![Claude](https://img.shields.io/badge/Anthropic-Claude-D4A27F.svg)](https://www.anthropic.com/)

[**Quickstart**](#-quickstart) · [**Architecture Overview**](#architecture-overview) · [**Usage**](#-usage) · [**Evaluation**](#-evaluation) · [**Citation**](#-citation)

</div>

---

## Overview

**StructLitRAG** is a specialized RAG pipeline for academic literature synthesis. Unlike open-ended Q&A tools (Elicit, Consensus, Perplexity), StructLitRAG enforces a structured analytical framework: every paper is decomposed and synthesized along **five fixed research dimensions** — *Problem · Method · Dataset · Results · Limitations*.

The target product output is twofold:

1. A **Literature Matrix** — a paper × dimension table that visualizes an entire corpus at a glance.
2. A **Related Work draft** — academic prose ready to export as Markdown, IEEE, or APA format, with BibTeX references.

The system is built from scratch (no LangChain or LlamaIndex) to maintain full transparency over each pipeline stage, and runs entirely on CPU with a local FAISS index.

> **Current status (2026-07-29):** ingestion, FAISS retrieval, single-dimension
> synthesis, application contracts, and the programmatic Literature Matrix core are
> implemented. Streamlit integration, export, and Sprint 4 evaluation are not
> implemented yet.
> See [docs/project_status.md](docs/project_status.md) for verification evidence
> and remaining work.

### Why StructLitRAG?

| Tool | Limitation | StructLitRAG Advantage |
|---|---|---|
| Elicit.org | Cloud-only; no custom PDF upload | Local corpus, offline-capable indexing |
| Consensus.app | Free-form Q&A only; no structured output | Dimension-aware Literature Matrix |
| Perplexity Academic | No custom corpus support | User-specified paper set via arXiv |
| **StructLitRAG** | — | Local FAISS, IEEE export, ablation-ready |

---

## Architecture Overview

StructLitRAG follows a Sprint 2-ready data flow: `ingest.py` searches arXiv, downloads PDFs, parses text, and chunks papers into `data/chunks/chunks.json`; `src/retrieval/indexer.py` embeds those chunks with `all-MiniLM-L6-v2` and saves a FAISS index; `query.py` then retrieves dimension-relevant chunks, extracts per-paper summaries with Claude Haiku (`claude-haiku-4-5-20251001`), and synthesizes a cross-paper paragraph with Claude Sonnet (`claude-sonnet-4-6`). In short:

```text
ingest → chunk → index → retrieve → synthesize
```

```
┌─────────────────────────────────────────────────────────────────┐
│                      INGESTION (Sprint 1)                       │
├─────────────────────────────────────────────────────────────────┤
│  arXiv API  ──►  PDF Downloader  ──►  PyMuPDF Parser            │
│   (search)        (local cache)        (header/footer filter)   │
│                                              │                  │
│                                              ▼                  │
│                                   tiktoken Chunker              │
│                                   (512 tok, overlap 64)         │
│                                              │                  │
│                                              ▼                  │
│                                       chunks.json               │
└─────────────────────────────────────────────────────────────────┘
                                              │
┌─────────────────────────────────────────────▼───────────────────┐
│                      RETRIEVAL (Sprint 2)                       │
├─────────────────────────────────────────────────────────────────┤
│  Sentence-Transformers  ──►  FAISS IndexFlatIP                  │
│  (all-MiniLM-L6-v2)          (L2-normalized, cosine search)     │
│                                              │                  │
│                                              ▼                  │
│             Dimension-Aware Query Templates × 5                 │
│            (Problem / Method / Dataset / Results / Limitations) │
│                                              │                  │
│                                              ▼                  │
│             Top-K Retrieval + Per-Paper Deduplication           │
└─────────────────────────────────────────────────────────────────┘
                                              │
┌─────────────────────────────────────────────▼───────────────────┐
│                     SYNTHESIS (Sprint 2-3)                      │
├─────────────────────────────────────────────────────────────────┤
│  Claude Haiku     ──►   Per-paper extraction                    │
│  claude-haiku-4-5-20251001 (cost-optimized)                     │
│                                              │                  │
│                                              ▼                  │
│  Claude Sonnet    ──►   Cross-paper synthesis per dimension     │
│  claude-sonnet-4-6 (quality-tier)                               │
└─────────────────────────────────────────────────────────────────┘
                                              │
┌─────────────────────────────────────────────▼───────────────────┐
│                    PLANNED OUTPUT (Sprint 3)                   │
├─────────────────────────────────────────────────────────────────┤
│   Literature Matrix  ·  Related Work Draft  ·  BibTeX           │
│                       (Streamlit UI)                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Current capabilities

- **arXiv ingestion** — Search, download, parse, and chunk text-based papers.
- **Local FAISS retrieval** — MiniLM embeddings and five dimension-aware query templates.
- **Validated synthesis** — Claude Haiku extraction and Claude Sonnet synthesis with
  citation/format checks, one bounded repair, and an explicit degraded fallback.
- **Structured provenance** — Versioned corpus, request, run, and workspace contracts.
- **Literature Matrix core** — Deterministic, JSON-safe paper-by-dimension aggregation
  with explicit usable, unavailable, not-run, partial, and degraded states.
- **Built from scratch** — No LangChain or LlamaIndex dependency.

## Planned capabilities

- Application orchestration across all five dimensions.
- Connected Streamlit display for the Literature Matrix.
- Markdown/IEEE Related Work and BibTeX export.
- BERTScore/human evaluation, ablation, and hosted deployment.

---

## Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 |
| RAM | 8 GB | 16 GB |
| Storage | 3 GB free | 5 GB |
| GPU | Not required | Not required |
| OS | Linux / macOS / Windows (WSL2) | Linux or macOS |
| Anthropic API Key | Required only for live Claude synthesis | — |

---

## 🚀 Quickstart

```bash
# Clone and enter the repository
git clone https://github.com/DongQuanz/StructLitRAG.git
cd StructLitRAG

# Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Configure API key
export ANTHROPIC_API_KEY="sk-ant-..."

# Step 1: ingest papers and create data/chunks/chunks.json
python ingest.py --query "vision transformer" --n 20

# Step 2: build the FAISS index from chunks
python src/retrieval/indexer.py --chunks data/chunks/chunks.json --output data/index

# Step 3: retrieve and synthesize one research dimension
python query.py --topic "vision transformer" --dimension Method --top-k 5
```

The CLI is the supported end-to-end interface. The Streamlit file is currently a
non-functional Sprint 1 skeleton, not an alternative production workflow.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/DongQuanz/StructLitRAG.git
cd StructLitRAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate           # Linux / macOS
# .venv\Scripts\activate            # Windows PowerShell
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` is the authoritative dependency list. Use
`requirements-dev.txt` in addition when running coverage or development tooling.

### 4. Configure your API key

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

For persistent configuration, add this line to your shell profile (`~/.bashrc`, `~/.zshrc`) or use a `.env` file with `python-dotenv`.

---

## 📖 Usage

### Step 1 — Ingest papers from arXiv

Search arXiv, download PDFs, extract text, and chunk into 512-token segments.

```bash
python ingest.py --query "vision transformer" --n 20
```

**Output:** `data/chunks/chunks.json` containing 150–400 chunks with full metadata.

```
[1/4] Searching arXiv: "vision transformer" → 20 papers found
[2/4] Downloading PDFs → data/pdfs/  (skipped: 2 scanned)
[3/4] Parsing and filtering header/footer noise...
[4/4] Chunking with tiktoken (512 tok, 64 overlap)...
✓ Generated 312 chunks → data/chunks/chunks.json
```

**Options**

| Flag | Description | Default |
|---|---|---|
| `--query` | arXiv search keyword (required) | — |
| `--n` | Number of papers to fetch | 20 |
| `--output` | Output directory | `data/chunks` |

### Step 2 — Build the FAISS index

Embed all chunks with `all-MiniLM-L6-v2` and build a local FAISS index. Run this **once after each ingest**.

```bash
python src/retrieval/indexer.py --chunks data/chunks/chunks.json --output data/index
```

**Output:** `data/index/index.faiss` and `data/index/metadata.json`.

**Expected output**

```
[Indexer] Loaded 150-400 chunks
Batches: 100%|██████████| ...
[Indexer] Saved 150-400 vectors → data/index/
```

### Step 3 — Query by dimension

Retrieve relevant chunks and synthesize a Related Work paragraph for a chosen dimension.

```bash
python query.py --topic "vision transformer" --dimension Method --top-k 5
```

**Available dimensions:** `Problem` · `Method` · `Dataset` · `Results` · `Limitations`

**Expected output**

```
[1/3] Retrieving top-5 chunks for dimension 'Method'...
Retrieved 5 chunks from 4 papers.

[2/3] Extracting per-paper summaries (Claude Haiku)...
[Haiku] Extracted 'Method' for: Attention Is All You Need...

[3/3] Synthesizing cross-paper paragraph (Claude Sonnet)...
============================================================
SYNTHESIS — METHOD | Topic: vision transformer
============================================================
<paragraph 150–200 words with citations [AuthorYear]>
============================================================
✅ Saved → data/synthesis/vision_transformer_Method.json
```

The saved JSON preserves the legacy fields `topic`, `dimension`, `top_k`, `n_papers`,
`paper_summaries`, and `synthesis`. It also includes `status`, `generation_mode`,
`contract_compliant`, `fallback_reason`, `warnings`, `citations_validated`, and `model_stages`.
A normal Claude synthesis is marked `generation_mode: "claude_sonnet"` and
`contract_compliant: true` only after the 150–200-word, format, and citation checks pass.
If Claude is unavailable or its response fails validation, the pipeline saves the local
context-only text for resilience but marks it `status: "degraded"`,
`generation_mode: "local_fallback"`, and `contract_compliant: false`. The CLI writes the
degradation warning to `stderr`, leaving the saved JSON machine-readable.

> Note: `src/retrieval/retriever.py` is an internal module used by `query.py`; it is not intended to be run directly from the CLI.

### Streamlit skeleton preview

```bash
streamlit run app/streamlit_app.py
```

Open your browser at `http://localhost:8501`.

This command opens the existing UI skeleton only. It does not run ingestion, retrieval,
the Literature Matrix, or export. Those integrations belong to Sprint 3.

| Page | Current behavior |
|---|---|
| 🔍 **Search & Ingest** | Validates the form and displays a placeholder |
| 📊 **Literature Matrix** | Displays mock data only |
| 📄 **Export** | Disabled placeholder |
| ⚙️ **Settings** | Stores settings in session state only |

---

## Project Structure

```
StructLitRAG/
├── ingest.py                       # CLI entry point — ingestion pipeline
├── query.py                        # CLI entry point — retrieval and synthesis
├── app/
│   └── streamlit_app.py            # Sprint 1 UI skeleton (not connected)
├── requirements.txt
├── requirements-dev.txt
├── README.md
│
├── src/
│   ├── application/
│   │   └── models.py               # Versioned corpus/run/workspace contracts
│   ├── ingestion/
│   │   ├── arxiv_search.py         # arXiv API client
│   │   ├── pdf_downloader.py       # PDF download with local cache
│   │   └── pdf_parser.py           # PyMuPDF text extraction
│   ├── indexing/
│   │   └── chunker.py              # Token-based chunker (tiktoken)
│   ├── retrieval/
│   │   ├── indexer.py              # FAISS index builder
│   │   └── retriever.py            # Dimension-aware retrieval
│   ├── synthesis/
│   │   └── synthesizer.py          # Claude Haiku + Sonnet integration
│   ├── output/                      # Matrix core; exporter is a placeholder
│   └── evaluation/                  # Sprint 4 placeholders
│
├── data/                           # All generated artifacts (gitignored)
│   ├── cache/                      # Downloaded PDFs
│   ├── chunks/chunks.json          # Tokenized chunks with metadata
│   ├── index/                      # FAISS index + metadata
│   └── synthesis/                  # Synthesis output JSON
│
├── benchmark/
│   ├── questions.json              # Current 10-question draft
│   └── reference_answers.json      # Empty placeholder
├── docs/                           # Status and completed research notes
├── notebooks/                      # Calibration plus ablation placeholder
└── tests/                          # Unit tests and Sprint 2 integration log
```

---

## Data Schema

Each chunk in `chunks.json` contains the original nine fields plus the implemented
`char_offset` traceability field:

```json
{
  "chunk_id":     "2010.11929_chunk_003",
  "paper_id":     "2010.11929",
  "title":        "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
  "authors":      ["Dosovitskiy, A.", "Beyer, L.", "Kolesnikov, A."],
  "year":         2021,
  "chunk_index":  3,
  "total_chunks": 47,
  "text":         "We split an image into fixed-size patches, linearly embed each...",
  "token_count":  498,
  "char_offset":  18432
}
```

---

## Dimension Query Templates

Each of the five research dimensions is associated with a fixed query template that biases retrieval toward the relevant content:

```python
DIMENSION_QUERIES = {
    "Problem":     "{topic}: research problem, challenge, motivation, gap in literature",
    "Method":      "{topic}: proposed method, model architecture, algorithm, approach",
    "Dataset":     "{topic}: dataset, benchmark, evaluation data, corpus, experiments",
    "Results":     "{topic}: results, performance, accuracy, SOTA, comparison, metrics",
    "Limitations": "{topic}: limitations, future work, weaknesses, drawbacks, scope",
}
```

This dimension-aware retrieval — together with the structured synthesis output — constitutes the **primary technical contribution** of StructLitRAG.

---

## 🧪 Evaluation

Sprint 4 evaluation is not executable yet. The repository currently contains:

- a completed BERTScore calibration notebook and
  [calibration note](docs/bertscore_calibration.md);
- a 10-question benchmark draft with inline reference answers;
- placeholder BERTScore, human-evaluation, and ablation modules.

The planned 20-question benchmark and automated evaluation command must not be treated
as available functionality.

### Planned human evaluation rubric

| Criterion | Question | Scale |
|---|---|---|
| **Faithfulness** | Does the output contain information not present in the source? | 0–2 |
| **Answer Relevancy** | Does the output address the queried dimension correctly? | 0–2 |
| **Citation Accuracy** | Are paper citations correct in name and year? | 0–2 |

### Planned ablation study

The evaluation framework supports controlled experiments across four variables:

| Variable | Values Tested | Primary Metric |
|---|---|---|
| Chunk size | 256 / **512** / 1024 tokens | BERTScore F1 |
| Overlap | 0 / **64** / 128 tokens | BERTScore F1 + Faithfulness |
| Top-K retrieval | 3 / **5** / 10 chunks | BERTScore F1 + token cost |
| Embedding model | **MiniLM-L6** vs mpnet-base | BERTScore F1 + latency |

*Baseline configuration shown in **bold**.*

---

## Planning cost estimate

The following is a project-planning estimate, not a measured guarantee. The recorded R3
prompt-refinement run and its observed cost are documented separately in
[docs/r3_prompt_refinement_pr_comment.md](docs/r3_prompt_refinement_pr_comment.md).

Per full pipeline run on 50 papers with 5 synthesis queries:

| Stage | Model | Estimated Cost |
|---|---|---|
| Per-paper extraction | Claude Haiku | ~$0.12 |
| Cross-paper synthesis (5 dimensions) | Claude Sonnet (input) | ~$0.24 |
| Synthesis output tokens | Claude Sonnet (output) | ~$0.12 |
| **Total per run** | | **~$0.48** |
| **Full development cycle (~30 runs)** | | **~$10–15** |

Verify current pricing at the [Anthropic API documentation](https://docs.claude.com).

---

## Known Limitations

- **arXiv-only scope.** Papers behind paywalls (Springer, ACM, IEEE Xplore) are not supported. This is a deliberate design decision documented in the project proposal.
- **Scanned PDFs are skipped.** Image-based PDFs cannot be text-extracted; they are logged and excluded. OCR support is out of scope.
- **Two-column layouts.** PyMuPDF generally handles these well, but reading order may be incorrect for unusually complex layouts.
- **Stateless CLI queries.** Each `query.py` invocation is independent; multi-turn
  follow-up is not implemented.
- **UI and export are not connected.** The current Streamlit app is a mock skeleton.
- **English-only.** The synthesis pipeline and BERTScore evaluation assume English-language papers.

---

## Roadmap

- [x] **Sprint 1 implementation** — Ingestion pipeline merged; committed Sprint 1
  end-to-end acceptance evidence is still incomplete
- [x] **Sprint 2** — RAG core (FAISS index + dimension retrieval + Claude synthesis)
- [ ] **Sprint 3** — Application contracts and Literature Matrix core complete;
  orchestration, UI, and IEEE/BibTeX export remain
- [ ] **Sprint 4** — Calibration and benchmark draft exist; executable evaluation,
  ablation, paper, and deployment remain

See [docs/project_status.md](docs/project_status.md) for the evidence-backed status and
[docs/next_work_packages.md](docs/next_work_packages.md) for the current execution
queue. The detailed Sprint 3 contract is maintained in the parent course workspace as
`markdown/Sprint3.md` and is intentionally not duplicated in this repository.

---

## Contributing

This is an academic course project (Computational Thinking, 2025–2026). External contributions are not currently accepted, but feel free to fork and adapt the pipeline for your own research workflows.

For bug reports or feature suggestions, please open an issue on the repository.

---

## 📚 Citation

If you use StructLitRAG in your research, please cite:

```bibtex
@misc{structlitrag2026,
  title        = {StructLitRAG: Dimension-Aware Retrieval-Augmented Generation
                  for Academic Literature Synthesis},
  author       = {Danh-Phuong Nguyen, Dong-Quan Ngo-Nguyen, Ngoc-Phuc Nguyen, Minh-Anh Nguyen},
  year         = {2026},
  howpublished = {\url{https://github.com/DongQuanz/StructLitRAG}},
  note         = {Computational Thinking Course Project, 2025--2026}
}
```
\* *All authors made equal contributions; the order is random.*

---

## Acknowledgments

- **arXiv** for open access to scientific papers.
- **Sentence-Transformers** ([Reimers and Gurevych, 2019](https://arxiv.org/abs/1908.10084)) for the MiniLM embedding model.
- **FAISS** ([Johnson et al., 2017](https://arxiv.org/abs/1702.08734)) for efficient similarity search.
- **BERTScore** ([Zhang et al., 2020](https://arxiv.org/abs/1904.09675)) for the semantic evaluation metric.
- **Anthropic Claude** for the language models powering extraction and synthesis.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

---

<div align="center">

**StructLitRAG** · Computational Thinking 2025–2026 · v2.0

</div>
