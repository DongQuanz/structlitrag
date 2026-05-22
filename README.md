<div align="center">

# StructLitRAG

**Dimension-Aware Retrieval-Augmented Generation for Academic Literature Synthesis**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Streamlit](https://img.shields.io/badge/streamlit-1.35%2B-FF4B4B.svg)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-orange.svg)](https://github.com/facebookresearch/faiss)
[![Claude](https://img.shields.io/badge/Anthropic-Claude-D4A27F.svg)](https://www.anthropic.com/)

[**Quickstart**](#-quickstart) · [**Architecture**](#architecture) · [**Usage**](#-usage) · [**Evaluation**](#-evaluation) · [**Citation**](#-citation)

</div>

---

## Overview

**StructLitRAG** is a specialized RAG pipeline for academic literature synthesis. Unlike open-ended Q&A tools (Elicit, Consensus, Perplexity), StructLitRAG enforces a structured analytical framework: every paper is decomposed and synthesized along **five fixed research dimensions** — *Problem · Method · Dataset · Results · Limitations*.

The output is twofold:

1. A **Literature Matrix** — a paper × dimension table that visualizes an entire corpus at a glance.
2. A **Related Work draft** — academic prose ready to export as Markdown, IEEE, or APA format, with BibTeX references.

The system is built from scratch (no LangChain or LlamaIndex) to maintain full transparency over each pipeline stage, and runs entirely on CPU with a local FAISS index.

### Why StructLitRAG?

| Tool | Limitation | StructLitRAG Advantage |
|---|---|---|
| Elicit.org | Cloud-only; no custom PDF upload | Local corpus, offline-capable indexing |
| Consensus.app | Free-form Q&A only; no structured output | Dimension-aware Literature Matrix |
| Perplexity Academic | No custom corpus support | User-specified paper set via arXiv |
| **StructLitRAG** | — | Local FAISS, IEEE export, ablation-ready |

---

## Architecture

### Sprint 2 Data Flow

The Sprint 2 pipeline extends the Sprint 1 ingestion output with indexing, retrieval, and synthesis:

```text
ingest → chunk → index → retrieve → synthesize
```

In practice, the flow is:

```text
arXiv search → PDF download → PDF parsing → chunking → FAISS indexing → dimension-aware retrieval → per-paper extraction → cross-paper synthesis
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
│  (cost-optimized)       (~$0.80/M input tokens)                 │
│                                              │                  │
│                                              ▼                  │
│  Claude Sonnet    ──►   Cross-paper synthesis per dimension     │
│  (quality-tier)         (~$3/M input tokens)                    │
└─────────────────────────────────────────────────────────────────┘
                                              │
┌─────────────────────────────────────────────▼───────────────────┐
│                         OUTPUT (Sprint 3)                       │
├─────────────────────────────────────────────────────────────────┤
│   Literature Matrix  ·  Related Work Draft  ·  BibTeX           │
│                       (Streamlit UI)                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Features

- **Dimension-aware synthesis** — Five fixed research dimensions ensure structured, comparable output across papers.
- **Literature Matrix** — Tabular paper × dimension overview for instant corpus visualization.
- **Dual-model cost optimization** — Claude Haiku for extraction, Claude Sonnet for synthesis (~$0.48/run on 50 papers).
- **Local and private** — FAISS index runs on CPU locally; user controls their own API key.
- **Publication-ready export** — Markdown, IEEE, APA formats with auto-generated BibTeX.
- **Ablation-ready** — Built-in support for comparing chunk size, overlap, top-K, and embedding model.
- **Built from scratch** — No LangChain or LlamaIndex dependency; every component is transparent and modifiable.

---

## Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 |
| RAM | 8 GB | 16 GB |
| Storage | 3 GB free | 5 GB |
| GPU | Not required | Not required |
| OS | Linux / macOS / Windows (WSL2) | Linux or macOS |
| Anthropic API Key | Required (~$15 credit) | — |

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

# Run the full pipeline
python ingest.py --query "vision transformer" --n 20
python src/retrieval/indexer.py --chunks data/chunks/chunks.json --output data/index
python query.py --topic "vision transformer" --dimension Method --top-k 5

# Or launch the web UI
streamlit run app.py
```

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

**`requirements.txt`**

```
arxiv>=2.1.0
pymupdf>=1.23
tiktoken>=0.7
sentence-transformers>=2.7
faiss-cpu>=1.8
anthropic>=0.30
bert-score>=0.3
streamlit>=1.35
numpy>=1.26
```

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

### Step 3 — Query by dimension

Retrieve relevant chunks and synthesize a Related Work paragraph for a chosen dimension.

```bash
python query.py --topic "vision transformer" --dimension Method --top-k 5
```

**Available dimensions:** `Problem` · `Method` · `Dataset` · `Results` · `Limitations`

**Expected CLI flow**

```
[1/3] Retrieving top-5 chunks for dimension 'Method'...
Retrieved 5 chunks from <N> papers.

[2/3] Extracting per-paper summaries (Claude Haiku)...

[3/3] Synthesizing cross-paper paragraph (Claude Sonnet)...
```

**Sample output**

```
============================================================
SYNTHESIS — METHOD | Topic: vision transformer
============================================================
Vision Transformers (ViT) adapt the self-attention mechanism from NLP to image
classification by dividing images into fixed-size patches and treating them as
token sequences [Dosovitskiy2021]. Liu et al. [Liu2021] extend this approach with
a hierarchical architecture using shifted windows to capture local context
efficiently. Touvron et al. [Touvron2021] demonstrate that ViT can be trained
effectively with strong data augmentation and knowledge distillation, reducing
the dependency on large-scale pretraining datasets...
============================================================
✓ Saved → data/synthesis/vision_transformer_Method.json
```

The saved JSON contains:

```text
topic
dimension
top_k
n_papers
paper_summaries
synthesis
```

### Optional — Test retrieval only

To verify retrieval without calling the synthesis API, run:

```bash
python -m src.retrieval.retriever --topic "vision transformer" --dimension Method --top-k 5
```

Example output:

```text
[1] score=0.5584  paper_id=2108.01390v5  Evo-ViT: Slow-Fast Token Evolution for Dynamic Vision Transformer
[2] score=0.5394  paper_id=2108.01390v5  Evo-ViT: Slow-Fast Token Evolution for Dynamic Vision Transformer
[3] score=0.5189  paper_id=2202.10108v2  ViTAEv2: Vision Transformer Advanced by Exploring Inductive Bias...
[4] score=0.5014  paper_id=2106.02277v1  Glance-and-Gaze Vision Transformer
[5] score=0.4892  paper_id=2206.10552v2  Vicinity Vision Transformer
```

The retriever applies per-paper deduplication, with a maximum of 2 chunks per paper.

### Step 4 — Launch the web UI

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

| Page | Function |
|---|---|
| 🔍 **Search & Ingest** | Enter keyword and paper count; pipeline runs automatically |
| 📊 **Literature Matrix** | Browse the paper × dimension table |
| 📄 **Export** | Download Related Work draft (Markdown / IEEE) and BibTeX |
| ⚙️ **Settings** | Configure API key, chunk size, overlap, top-K |

---

## Project Structure

```
StructLitRAG/
├── ingest.py                       # CLI entry point — ingestion pipeline
├── query.py                        # CLI entry point — retrieval and synthesis
├── app.py                          # Streamlit web application
├── requirements.txt
├── README.md
├── LICENSE
│
├── src/
│   ├── ingestion/
│   │   ├── arxiv_search.py         # arXiv API client
│   │   └── pdf_downloader.py       # PDF download with local cache
│   ├── processing/
│   │   ├── pdf_parser.py           # PyMuPDF text extraction
│   │   └── chunker.py              # Token-based chunker (tiktoken)
│   ├── retrieval/
│   │   ├── indexer.py              # FAISS index builder
│   │   └── retriever.py            # Dimension-aware retrieval
│   └── synthesis/
│       └── synthesizer.py          # Claude Haiku + Sonnet integration
│
├── data/                           # All generated artifacts (gitignored)
│   ├── pdfs/                       # Downloaded PDFs
│   ├── chunks/chunks.json          # Tokenized chunks with metadata
│   ├── index/                      # FAISS index + metadata
│   └── synthesis/                  # Synthesis output JSON
│
├── tests/                          # Unit and integration tests
│   ├── test_arxiv_search.py
│   ├── test_chunker.py
│   └── test_retriever.py
│
└── eval/                           # Evaluation framework
    ├── benchmark.json              # 20 Q&A pairs with expected answers
    ├── eval_bertscore.py           # Automated BERTScore evaluation
    └── human_eval_rubric.md        # Human evaluation guidelines
```

---

## Data Schema

Each chunk in `chunks.json` contains exactly **9 required keys**:

```json
{
  "chunk_id":     "2010.11929_chunk_003",
  "paper_id":     "2010.11929",
  "title":        "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
  "authors":      "Dosovitskiy, A., Beyer, L., Kolesnikov, A., ...",
  "year":         2021,
  "chunk_index":  3,
  "total_chunks": 47,
  "text":         "We split an image into fixed-size patches, linearly embed each...",
  "token_count":  498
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

### Automated — BERTScore

```bash
python eval/eval_bertscore.py \
    --synthesis data/synthesis/ \
    --benchmark eval/benchmark.json
```

Reports BERTScore Precision, Recall, and F1 against expert-written reference answers on a 20-question benchmark. Target: **F1 ≥ 0.85**.

### Human Evaluation Rubric

| Criterion | Question | Scale |
|---|---|---|
| **Faithfulness** | Does the output contain information not present in the source? | 0–2 |
| **Answer Relevancy** | Does the output address the queried dimension correctly? | 0–2 |
| **Citation Accuracy** | Are paper citations correct in name and year? | 0–2 |

### Ablation Study

The evaluation framework supports controlled experiments across four variables:

| Variable | Values Tested | Primary Metric |
|---|---|---|
| Chunk size | 256 / **512** / 1024 tokens | BERTScore F1 |
| Overlap | 0 / **64** / 128 tokens | BERTScore F1 + Faithfulness |
| Top-K retrieval | 3 / **5** / 10 chunks | BERTScore F1 + token cost |
| Embedding model | **MiniLM-L6** vs mpnet-base | BERTScore F1 + latency |

*Baseline configuration shown in **bold**.*

---

## API Cost Estimation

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

## Troubleshooting

### Missing FAISS index

If `query.py` or `retriever.py` cannot find `data/index/index.faiss` or `data/index/metadata.json`, rebuild the index:

```bash
python src/retrieval/indexer.py --chunks data/chunks/chunks.json --output data/index
```

### Missing API key

If the synthesis step fails because `ANTHROPIC_API_KEY` is not set, configure the key before running `query.py` end-to-end.

Indexing and retrieval can still be tested without the API key.

### arXiv HTTP 429

If arXiv returns HTTP 429, wait a few minutes and rerun the ingestion command. This is usually caused by rate limiting.

---

## Known Limitations

- **arXiv-only scope.** Papers behind paywalls (Springer, ACM, IEEE Xplore) are not supported. This is a deliberate design decision documented in the project proposal.
- **Scanned PDFs are skipped.** Image-based PDFs cannot be text-extracted; they are logged and excluded. OCR support is out of scope.
- **Two-column layouts.** PyMuPDF generally handles these well, but reading order may be incorrect for unusually complex layouts.
- **Stateless CLI queries.** Each `query.py` invocation is independent; multi-turn follow-up is only available through the Streamlit UI's session state.
- **English-only.** The synthesis pipeline and BERTScore evaluation assume English-language papers.

---

## Roadmap

- [x] **Sprint 1** — Data ingestion pipeline (arXiv → chunks.json)
- [ ] **Sprint 2** — RAG core (FAISS index + dimension retrieval + Claude synthesis)
- [ ] **Sprint 3** — Streamlit UI + Literature Matrix + IEEE/BibTeX export
- [ ] **Sprint 4** — Ablation study + BERTScore evaluation + paper draft + HuggingFace Spaces deployment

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
