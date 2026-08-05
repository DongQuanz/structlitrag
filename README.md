<div align="center">

# StructLitRAG

**Dimension-Aware Retrieval-Augmented Generation for Traceable Academic Literature Synthesis**

Turn a selected collection of arXiv papers into a structured, evidence-linked literature review workspace.

<p>
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Gradio interface" src="https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white">
  <img alt="arXiv discovery" src="https://img.shields.io/badge/Discovery-arXiv-B31B1B?logo=arxiv&logoColor=white">
  <img alt="Local-first workflow" src="https://img.shields.io/badge/Workflow-Local--first-16A085">
  <img alt="Apache License 2.0" src="https://img.shields.io/badge/License-Apache--2.0-D22128?logo=apache&logoColor=white">
</p>

[Why StructLitRAG](#-why-structlitrag) · [Workflow](#-how-it-works) · [Quickstart](#-quickstart) · [Outputs](#-traceable-outputs) · [Documentation](#-documentation)

</div>

---

> **Note:** StructLitRAG is a research aid, not an autonomous reviewer. Its generated text is a draft and must be checked against the cited papers before academic use.

## ✨ Why StructLitRAG

Conventional semantic search can find relevant passages, but literature review work also needs a stable comparison frame and a visible trail back to each source. StructLitRAG organizes every selected paper around five canonical research dimensions:

<div align="center">

`Problem` · `Method` · `Dataset` · `Results` · `Limitations`

</div>

The application keeps per-paper findings separate from cross-paper synthesis. This makes missing evidence, partial results, and uncertainty easier to inspect instead of hiding them inside a single generated narrative.

| | Capability | What it provides |
| :---: | --- | --- |
| 🔎 | Exact paper selection | Repeated arXiv search with retained paper and source-version identities |
| 🧩 | Structured comparison | The same requested dimensions applied to every selected paper |
| 🔗 | Evidence and Provenance | Paper, chunk, retrieval, and run references retained with generated results |
| 🧱 | Literature Matrix | One evidence-derived cell per paper and requested dimension |
| 🚦 | Explicit result states | Unavailable, partial, degraded, and failed outcomes remain visible |
| 📦 | Portable workspace | canonical JSON as the validated representation for every rendered view |
| 🛡️ | Human review boundary | Generated prose is clearly presented as a draft requiring verification |

## 🚀 How it works

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 42, "rankSpacing": 64}, "themeVariables": {"fontSize": "18px"}}}%%
flowchart LR
    A["<b>1. Find papers</b><br/>Search arXiv and select 2–10 papers"]
    B["<b>2. Configure review</b><br/>Choose a topic and review dimensions"]
    C["<b>3. Generate explicitly</b><br/>Index papers, retrieve evidence, and build the matrix"]
    D["<b>4. Inspect and export</b><br/>Review the draft, sources, and result states"]

    A --> B --> C --> D

    classDef source fill:#FDECEC,stroke:#B31B1B,color:#651919,font-size:18px;
    classDef process fill:#EAF3FF,stroke:#3776AB,color:#17365D,font-size:18px;
    classDef result fill:#E9F8F1,stroke:#16805D,color:#0D4D39,font-size:18px;
    class A source;
    class B,C process;
    class D result;
```

1. **Find papers** — search arXiv by topic and add exact papers to the basket.
2. **Configure review** — enter a topic or research question and select one or more dimensions.
3. **Generate explicitly** — prepare the corpus, retrieve evidence, extract findings, and synthesize the Related Work view.
4. **Inspect before export** — review the matrix, narrative, references, and all visible result states.

Changing the selected papers or review configuration invalidates stale output. Navigation, language changes, appearance changes, and ordinary rerenders do not start analysis.

## ⚡ Quickstart

StructLitRAG targets Python 3.11. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Generation uses the configured model provider. Configure the required provider credential in the local process environment before selecting **Generate**. Keep credentials outside tracked files and follow the provider SDK guidance for local setup.

Launch the Gradio application:

```bash
python -m app.gradio_app
```

Then open `http://127.0.0.1:7860/`. Paper discovery requires network access to arXiv; launching the interface alone does not search for papers or start analysis.

## 📤 Traceable outputs

All output views are derived from one validated workspace so they remain consistent with each other.

| Output | Purpose |
| --- | --- |
| **Literature Matrix** | Preserves per-paper extraction and keeps it distinct from corpus-level interpretation |
| **Related Work draft** | Presents cross-paper synthesis with a visible human-review boundary |
| **References** | Supports bounded citation rendering and truthful `@misc` BibTeX without inventing venue, DOI, page, or publication metadata |
| **Portable exports** | Provides canonical JSON, derived Markdown, LaTeX, citation text, BibTeX, and matrix CSV views |

## 🏗️ Architecture

The Gradio layer emits user intents. Application services own corpus readiness, execution authority, progress, and persistence. Retrieval and synthesis modules operate behind those services, while output modules validate and render detached workspace records.

```text
StructLitRAG/
|-- app/                    Gradio UI and application coordination
|-- src/
|   |-- application/       Requests, lifecycle, and workspace services
|   |-- ingestion/         arXiv acquisition, PDF parsing, and chunk preparation
|   |-- indexing/          Embedding and index materialization
|   |-- retrieval/         Dimension-aware evidence retrieval
|   |-- synthesis/         Per-paper extraction and cross-paper synthesis
|   `-- output/            Validation and deterministic exports
|-- docs/                  Public usage, architecture, and policy documentation
|-- scripts/               Maintenance and validation commands
`-- tests/                 Unit, integration, contract, and UI tests
```

For component boundaries, data flow, state, and trust boundaries, see [Architecture](docs/architecture.md).

## ✅ Verification

Run the repository checks before contributing changes:

```bash
ruff check .
ruff format --check .
pytest -q
python scripts/check_artifacts.py
```

## 🔭 Scope and limitations

StructLitRAG currently provides a public, local-first workflow for arXiv paper discovery, exact paper selection, dimension-aware retrieval, evidence-grounded synthesis, traceable results, and deterministic exports. The interface includes English/Vietnamese copy and light/dark appearance controls.

Retrieval similarity is a ranking signal, not factual confidence. A source reference does not prove sentence-level entailment, and generated text may omit evidence or misstate a source. Human verification remains required.

The current interface does not claim authentication, arbitrary public file upload, cloud hosting, page-level citation mapping, automatic systematic-review screening, or a finished academic manuscript.

## 📖 Documentation

- [Application usage](docs/application-usage.md) — discovery, configuration, result states, exports, and recovery.
- [Architecture](docs/architecture.md) — component boundaries, data flow, state, and trust boundaries.
- [Artifact and security policy](docs/artifact-policy.md) — tracked-file rules and local-runtime exclusions.
- [Provenance and citation identity](docs/provenance-and-citation-identity.md) — evidence references and deterministic citation keys.

## ⚖️ License

StructLitRAG is licensed under the [Apache License 2.0](LICENSE). You may use, modify, and distribute the code under its terms.

---

<div align="center">

Built for literature synthesis that stays structured, inspectable, and traceable.

</div>
