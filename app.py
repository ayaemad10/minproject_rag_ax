"""
app.py — AX Space Technologies AI Knowledge Assistant.

A ChatGPT-style Streamlit chatbot backed by the hybrid RAG pipeline in
rag_pipeline.py. Dark, space-inspired theme (black / navy / cyan / white).

Run with:  streamlit run app.py
"""

import os
import time
import streamlit as st

from rag_pipeline import RagPipeline

# Streamlit Cloud (and some other hosts) don't guarantee the process's
# working directory matches this file's directory, which is why relative
# paths like "data/documents.json" can raise FileNotFoundError there even
# though they work fine when run locally as `streamlit run app.py` from
# this folder. Anchor every path to this file's location instead.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_PATH = os.path.join(BASE_DIR, "data", "documents.json")
QUERIES_PATH = os.path.join(BASE_DIR, "data", "queries.json")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.png")

# --------------------------------------------------------------------------
# Page config + theme
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AX Space Technologies | AI Knowledge Assistant",
    page_icon=LOGO_PATH,
    layout="wide",
)

DARK_CSS = """
<style>
:root {
    --ax-bg: #05070f;
    --ax-panel: #0b0f1e;
    --ax-navy: #10163a;
    --ax-cyan: #22d3ee;
    --ax-white: #f1f5f9;
    --ax-muted: #8b93b0;
}
.stApp {
    background: radial-gradient(circle at 20% 0%, #0d1230 0%, #05070f 55%);
    color: var(--ax-white);
}
section[data-testid="stSidebar"] {
    background: var(--ax-panel);
    border-right: 1px solid #1c2440;
}
.ax-header {
    display: flex;
    align-items: center;
    gap: 16px;
    padding: 10px 4px 20px 4px;
    border-bottom: 1px solid #1c2440;
    margin-bottom: 18px;
}
.ax-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--ax-white);
    letter-spacing: 0.5px;
    margin: 0;
}
.ax-subtitle {
    color: var(--ax-cyan);
    font-size: 0.9rem;
    margin: 0;
    letter-spacing: 0.5px;
}
.chat-bubble-user {
    background: var(--ax-navy);
    border: 1px solid #263066;
    color: var(--ax-white);
    padding: 12px 16px;
    border-radius: 14px 14px 2px 14px;
    margin: 6px 0;
    max-width: 80%;
    margin-left: auto;
}
.chat-bubble-assistant {
    background: var(--ax-panel);
    border: 1px solid #1c2440;
    border-left: 3px solid var(--ax-cyan);
    color: var(--ax-white);
    padding: 12px 16px;
    border-radius: 14px 14px 14px 2px;
    margin: 6px 0;
    max-width: 85%;
}
.ax-badge-current {
    background: rgba(34, 211, 238, 0.15);
    color: var(--ax-cyan);
    border: 1px solid var(--ax-cyan);
    border-radius: 999px;
    padding: 1px 10px;
    font-size: 0.72rem;
    font-weight: 600;
}
.ax-badge-outdated {
    background: rgba(248, 113, 113, 0.12);
    color: #f87171;
    border: 1px solid #f87171;
    border-radius: 999px;
    padding: 1px 10px;
    font-size: 0.72rem;
    font-weight: 600;
}
.ax-meta {
    color: var(--ax-muted);
    font-size: 0.78rem;
    margin-top: 6px;
}
.ax-warning {
    background: rgba(248, 113, 113, 0.08);
    border: 1px solid rgba(248, 113, 113, 0.4);
    color: #fca5a5;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 0.82rem;
    margin-top: 8px;
}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Pipeline (cached across reruns)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Indexing AX Space Technologies knowledge base...")
def get_pipeline():
    return RagPipeline(DOCUMENTS_PATH, QUERIES_PATH)


pipeline = get_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------------------------------
# Sidebar controls
# --------------------------------------------------------------------------
def _active_llm_backend_label() -> str:
    forced = os.environ.get("LLM_BACKEND", "auto").lower()
    if forced == "openai" or (forced == "auto" and os.environ.get("OPENAI_API_KEY")):
        return "OpenAI (gpt-4o-mini)"
    if forced == "ollama" or (forced == "auto" and os.environ.get("OLLAMA_HOST")):
        return f"Ollama ({os.environ.get('OLLAMA_MODEL', 'llama3')})"
    if forced == "huggingface" or (forced == "auto" and (os.environ.get("HF_API_TOKEN") or os.environ.get("HF_MODEL"))):
        return f"Hugging Face ({os.environ.get('HF_MODEL', 'mistralai/Mistral-7B-Instruct-v0.2')})"
    return "none configured — offline extractive fallback"


with st.sidebar:
    st.markdown("### Settings")
    retriever_choice = st.selectbox("Retriever", ["hybrid", "tfidf", "embedding"], index=0)
    alpha = st.slider("Hybrid alpha (TF-IDF weight)", 0.0, 1.0, 0.5, 0.1,
                       help="1.0 = pure TF-IDF, 0.0 = pure embedding")
    prompt_level = st.selectbox("Prompt strictness", ["strict", "better", "weak"], index=0)

    st.markdown("##### Retrieval refinement")
    candidate_pool = st.slider("Candidate pool size", 4, 12, 8,
                                help="How many chunks to retrieve before thresholding/re-ranking")
    min_similarity = st.slider("Min relative similarity", 0.0, 0.9, 0.35, 0.05,
                                help="Chunks scoring below this fraction of the top hit are dropped as irrelevant")
    diversity_lambda = st.slider("MMR relevance weight (λ)", 0.0, 1.0, 0.7, 0.05,
                                  help="1.0 = pure relevance, 0.0 = pure diversity — controls redundant-chunk removal")
    final_top_n = st.slider("Chunks kept for context", 2, 6, 4)

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.markdown("---")
    st.caption(f"LLM backend: `{_active_llm_backend_label()}`")
    st.caption(f"Embedding backend: `{pipeline.embedding.backend}`")
    st.caption(f"Documents indexed: {len(pipeline.documents)} · Chunks: {len(pipeline.chunks)}")

pipeline.set_hybrid_alpha(alpha)

# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.image(LOGO_PATH, width=64)
with col_title:
    st.markdown(
        '<p class="ax-title">AX Space Technologies</p>'
        '<p class="ax-subtitle">AI Knowledge Assistant for Space Systems Engineering</p>',
        unsafe_allow_html=True,
    )

st.markdown("<div class='ax-header'></div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Chat history render
# --------------------------------------------------------------------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='chat-bubble-user'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat-bubble-assistant'>{msg['content']}</div>", unsafe_allow_html=True)
        meta = msg.get("meta")
        if meta:
            with st.expander(f"📚 Sources ({len(meta['referenced_documents'])}) · {meta['execution_time_sec']}s · {meta['generation_backend']}"):
                for s in meta["referenced_documents"]:
                    badge_cls = "ax-badge-current" if s["status"] == "CURRENT" else "ax-badge-outdated"
                    st.markdown(
                        f"**{s['title']}**  &nbsp; <span class='{badge_cls}'>{s['status']}</span>  "
                        f"<span class='ax-meta'>· {s['effective_date']} · similarity {s['score']}</span>",
                        unsafe_allow_html=True,
                    )
                if meta.get("outdated_ignored"):
                    names = ", ".join(s["title"] for s in meta["outdated_ignored"])
                    st.markdown(
                        f"<div class='ax-warning'>⚠️ {len(meta['outdated_ignored'])} outdated "
                        f"document(s) were retrieved but excluded from the answer: {names}</div>",
                        unsafe_allow_html=True,
                    )
                ref = meta.get("refinement")
                if ref:
                    st.markdown(
                        f"<span class='ax-meta'>Refinement: {ref['candidates_considered']} candidates → "
                        f"{ref['dropped_low_similarity']} dropped (low similarity) → "
                        f"{ref['dropped_redundant']} dropped (redundant) → "
                        f"{ref['kept_after_threshold_and_rerank']} kept for context</span>",
                        unsafe_allow_html=True,
                    )

# --------------------------------------------------------------------------
# Input box
# --------------------------------------------------------------------------
user_query = st.chat_input("Ask about CubeSats, ADCS, propulsion, power, ops, safety...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.markdown(f"<div class='chat-bubble-user'>{user_query}</div>", unsafe_allow_html=True)

    placeholder = st.empty()
    placeholder.markdown(
        "<div class='chat-bubble-assistant'>AX Assistant is typing"
        "<span class='ax-meta'> ● ● ●</span></div>",
        unsafe_allow_html=True,
    )

    result = pipeline.answer(
        user_query,
        retriever=retriever_choice,
        top_k=final_top_n,
        candidate_pool=candidate_pool,
        min_similarity=min_similarity,
        diversity_lambda=diversity_lambda,
        prompt_level=prompt_level,
        allow_outdated=False,
    )

    placeholder.empty()
    st.markdown(f"<div class='chat-bubble-assistant'>{result['answer']}</div>", unsafe_allow_html=True)

    with st.expander(
        f"📚 Sources ({len(result['referenced_documents'])}) · "
        f"{result['execution_time_sec']}s · {result['generation_backend']}"
    ):
        for s in result["referenced_documents"]:
            badge_cls = "ax-badge-current" if s["status"] == "CURRENT" else "ax-badge-outdated"
            st.markdown(
                f"**{s['title']}**  &nbsp; <span class='{badge_cls}'>{s['status']}</span>  "
                f"<span class='ax-meta'>· {s['effective_date']} · similarity {s['score']}</span>",
                unsafe_allow_html=True,
            )
        if result.get("outdated_ignored"):
            names = ", ".join(s["title"] for s in result["outdated_ignored"])
            st.markdown(
                f"<div class='ax-warning'>⚠️ {len(result['outdated_ignored'])} outdated "
                f"document(s) were retrieved but excluded from the answer: {names}</div>",
                unsafe_allow_html=True,
            )
        ref = result.get("refinement")
        if ref:
            st.markdown(
                f"<span class='ax-meta'>Refinement: {ref['candidates_considered']} candidates → "
                f"{ref['dropped_low_similarity']} dropped (low similarity) → "
                f"{ref['dropped_redundant']} dropped (redundant) → "
                f"{ref['kept_after_threshold_and_rerank']} kept for context</span>",
                unsafe_allow_html=True,
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "meta": result,
    })
