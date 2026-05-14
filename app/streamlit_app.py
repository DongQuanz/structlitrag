"""
StructLitRAG — Streamlit Application Skeleton
Sprint 1 / P3: Repo setup + Streamlit skeleton
"""

import streamlit as st

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="StructLitRAG",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
_defaults = {
    "papers": [],
    "chunks": [],
    "index_ready": False,
    "matrix": None,
    "api_key": "",
    "chunk_size": 512,
    "overlap": 64,
    "top_k": 5,
}
for key, val in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ─────────────────────────────────────────────
# Sidebar navigation (4 tabs)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 StructLitRAG")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        [
            "🔍 Search & Ingest",
            "📊 Literature Matrix",
            "📄 Export",
            "⚙️ Settings",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # Status indicator
    if st.session_state.index_ready:
        st.success(f"✅ Index ready — {len(st.session_state.chunks)} chunks")
    else:
        st.warning("⚠️ No index built yet")

    st.caption(f"Papers loaded: {len(st.session_state.papers)}")

# ─────────────────────────────────────────────
# Page: Search & Ingest
# ─────────────────────────────────────────────
if page == "🔍 Search & Ingest":
    st.title("🔍 Search & Ingest Papers")
    st.markdown("Query arXiv, download PDFs, parse and chunk them into `data/chunks/chunks.json`.")

    with st.form("search_form"):
        col1, col2 = st.columns([3, 1])
        with col1:
            query = st.text_input(
                "Research topic",
                placeholder="e.g., vision transformer self-supervised learning",
            )
        with col2:
            n_papers = st.number_input("# papers", min_value=1, max_value=50, value=20, step=1)

        submitted = st.form_submit_button("🚀 Search & Build Index", type="primary")

    if submitted:
        if not query.strip():
            st.error("Please enter a research topic.")
        else:
            st.info(f"⏳ Pipeline not connected yet (Sprint 2). Query: **{query}** | N={n_papers}")
            # Sprint 2 hook:
            # results = arxiv_search(query, n_papers)
            # pdfs   = pdf_downloader(results)
            # chunks = pdf_parser + chunker(pdfs)
            # embed + index(chunks)
            # st.session_state.papers = results
            # st.session_state.chunks = chunks
            # st.session_state.index_ready = True

    st.markdown("---")
    st.subheader("Pipeline status")
    steps = {
        "arXiv Search": "🔜 Sprint 2",
        "PDF Download": "🔜 Sprint 2",
        "PDF Parse & Chunk": "🔜 Sprint 2",
        "Embed & Index": "🔜 Sprint 2",
    }
    cols = st.columns(len(steps))
    for col, (step, status) in zip(cols, steps.items()):
        col.metric(step, status)

# ─────────────────────────────────────────────
# Page: Literature Matrix
# ─────────────────────────────────────────────
elif page == "📊 Literature Matrix":
    st.title("📊 Literature Matrix")
    st.markdown(
        "5-dimension analysis matrix across all ingested papers: "
        "**Method · Dataset · Metric · Contribution · Limitation**."
    )

    if not st.session_state.index_ready:
        st.warning("No index found. Run **Search & Ingest** first.")
    else:
        # Sprint 3 hook: render st.dataframe with 5 dimension columns
        st.info("Matrix will be displayed here (Sprint 3).")

    # Mock preview table
    st.markdown("#### Preview (mock data)")
    import pandas as pd

    mock = pd.DataFrame(
        {
            "Title": ["Paper A", "Paper B", "Paper C"],
            "Method": ["ViT", "BERT", "ResNet"],
            "Dataset": ["ImageNet", "GLUE", "CIFAR-100"],
            "Metric": ["Top-1 Acc", "F1", "mAP"],
            "Contribution": ["Attention for vision", "Pre-training NLP", "Residual learning"],
            "Limitation": ["High compute", "Domain gap", "Fixed arch"],
        }
    )
    st.dataframe(mock, use_container_width=True)

# ─────────────────────────────────────────────
# Page: Export
# ─────────────────────────────────────────────
elif page == "📄 Export":
    st.title("📄 Export Related Work")
    st.markdown("Generate and export a structured *Related Work* section.")

    st.info("Export will be available after Sprint 3.")

    with st.form("export_form"):
        export_format = st.selectbox(
            "Output format", ["Markdown (.md)", "LaTeX (.tex)", "Plain text (.txt)"]
        )
        max_words = st.slider("Max word count", 200, 2000, 600, step=100)
        include_citations = st.checkbox("Include inline citations", value=True)
        export_btn = st.form_submit_button("📥 Export (mock)", disabled=True)

    st.caption("Button disabled — pipeline not connected yet.")

# ─────────────────────────────────────────────
# Page: Settings
# ─────────────────────────────────────────────
elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    st.markdown("Configure API keys and pipeline parameters.")

    st.subheader("🔑 API Keys")
    api_key = st.text_input(
        "Anthropic API Key",
        type="password",
        key="api_key_input",
        value=st.session_state.api_key,
        help="Used for LLM-based synthesis in Sprint 3+.",
    )
    if api_key != st.session_state.api_key:
        st.session_state.api_key = api_key
        st.success("API key updated.")

    st.markdown("---")
    st.subheader("🔧 Chunking parameters")

    col1, col2, col3 = st.columns(3)
    with col1:
        chunk_size = st.number_input(
            "Chunk size (tokens)",
            min_value=128,
            max_value=1024,
            value=st.session_state.chunk_size,
            step=64,
        )
    with col2:
        overlap = st.number_input(
            "Overlap (tokens)",
            min_value=0,
            max_value=256,
            value=st.session_state.overlap,
            step=16,
        )
    with col3:
        top_k = st.number_input(
            "Top-K retrieval",
            min_value=1,
            max_value=15,
            value=st.session_state.top_k,
            step=1,
        )

    if st.button("💾 Save settings", type="primary"):
        st.session_state.chunk_size = chunk_size
        st.session_state.overlap = overlap
        st.session_state.top_k = top_k
        st.success("Settings saved to session state.")

    st.markdown("---")
    st.subheader("🗑️ Reset")
    if st.button("Reset session state", type="secondary"):
        for key in ["papers", "chunks", "index_ready", "matrix"]:
            st.session_state[key] = _defaults[key]
        st.warning("Session state cleared.")
