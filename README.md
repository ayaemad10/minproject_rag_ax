# AX Space Technologies — Mini RAG Pipeline

A complete Retrieval-Augmented Generation (RAG) capstone project: a curated
20-document engineering corpus, three retrievers (TF-IDF, embedding,
hybrid) with full evaluation, a grounded/citation-forcing generation layer,
error analysis, and a Streamlit chatbot UI — all for a fictional aerospace
company, **AX Space Technologies**.

## Project structure

```
ax_rag/
├── app.py                     # Streamlit chatbot UI
├── rag_pipeline.py            # Orchestration + Precision/Recall/HitRate/MRR evaluation
├── retriever.py                # TF-IDF / Embedding (MiniLM) / Hybrid retrievers
├── reranker.py                  # Similarity thresholding + MMR re-ranking/dedup
├── generator.py                # Weak/Better/Strict prompts + multi-backend LLM generation
├── utils.py                    # Load, clean, chunk, and build labeled context
├── mini_rag_pipeline.ipynb     # Capstone notebook — all 6 tasks, fully executed
├── requirements.txt
├── data/
│   ├── build_corpus.py         # Generates documents.json / queries.json
│   ├── documents.json          # 20-document corpus (2 outdated pairs, 3 paraphrase traps)
│   └── queries.json            # 15 evaluation queries (4 paraphrase pairs) + ground truth
├── assets/
│   └── logo.png                # AX Space Technologies logo
└── RAG_INDEX/                  # Reserved for a persisted vector index cache
```

## Running it

```bash
pip install -r requirements.txt

# Notebook
jupyter notebook mini_rag_pipeline.ipynb

# Chatbot
streamlit run app.py
```

No API key is required for either — the pipeline runs fully offline with a
grounded extractive fallback. To use a real LLM, set one of:

```bash
# OpenAI
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini        # optional, this is the default

# Ollama (local)
export OLLAMA_HOST=http://localhost:11434   # optional, this is the default
export OLLAMA_MODEL=llama3                  # optional, this is the default

# Hugging Face (local transformers pipeline, or hosted Inference API)
export HF_MODEL=mistralai/Mistral-7B-Instruct-v0.2   # optional, this is the default
export HF_API_TOKEN=hf_...                            # optional, only for the hosted API

# Optional: force one backend instead of auto-trying OpenAI -> Ollama -> HF
export LLM_BACKEND=openai   # or ollama / huggingface
```

## Design notes

- **Corpus**: `data/documents.json` is self-authored, fictional AX Space
  Technologies content (not extracted from any external source), covering
  CubeSats, ADCS, propulsion, power, ground stations, telemetry, collision
  avoidance, debris mitigation, orbital mechanics, launch ops, and safety.
  It includes two current/outdated conflicting pairs (CubeSat Design Spec
  v14 vs v13; Power Budget Margin Policy v2 vs v1) and three paraphrase-trap
  document groups (reaction wheel sizing vs sensor calibration; antenna
  handoff vs link budget; collision avoidance vs debris mitigation).

- **Embedding retriever**: written against
  `sentence-transformers/all-MiniLM-L6-v2`. If the package/model can't be
  loaded (e.g. no network, as in the sandbox this project was authored in),
  it automatically falls back to an offline TF-IDF→TruncatedSVD (LSA)
  embedding so the whole pipeline still runs with zero external calls. No
  code changes are needed to use real MiniLM — just have
  `sentence-transformers` installed with network access to fetch weights.

- **Retrieval refinement** (`reranker.py`): `RagPipeline.answer()` retrieves
  a wide candidate pool (default 8 chunks), then (1) drops chunks scoring
  below a *relative* similarity floor (default 35% of the pool's top
  score, with a small absolute floor so genuinely off-topic questions get
  every candidate dropped and correctly refused instead of answered from
  noise), then (2) applies Maximal Marginal Relevance re-ranking to keep
  chunks that are relevant *and* non-redundant with each other, before
  handing the survivors to the context builder. Every answer's `refinement`
  field reports how many candidates were considered and dropped at each
  step, and the Streamlit sidebar exposes both thresholds as live sliders.

- **Generation** (`generator.py`): `generate_answer()` tries real LLM
  backends in order — **OpenAI → Ollama → Hugging Face** (local
  `transformers` pipeline, or the hosted Inference API if `HF_API_TOKEN` is
  set) — using whichever responds first, or a single forced backend via
  `LLM_BACKEND`. If none are reachable, it falls back to a deterministic
  **extractive** generator that only ever emits sentences copied from the
  retrieved, filtered, re-ranked context, favors the top-ranked source, and
  caps itself to a few sentences for concision — a provable,
  zero-hallucination path with no external dependency.

- **Grounding**: the context builder always filters out `is_current: false`
  documents before context assembly (configurable), deduplicates by
  document, caps context at 150 words, and labels every source with title,
  effective date, and CURRENT/OUTDATED. The Streamlit UI surfaces a warning
  whenever outdated documents were retrieved but excluded, plus a one-line
  readout of how many candidates were dropped as irrelevant vs. redundant.

## Notebook contents (mini_rag_pipeline.ipynb)

1. Corpus (Task 1) — load and inspect the 20 documents, including the two
   conflicting current/outdated pairs.
2. Queries and ground truth (Task 2).
3. Cleaning, chunking, indexing, and full retrieval evaluation (Task 3) —
   Precision@3 / Recall@3 / HitRate@3 / MRR for TF-IDF, embedding, and
   hybrid at three alpha values, with bar-chart and alpha-sweep
   visualizations.
4. Context builder (Task 4) for five queries, plus a worked
   current-vs-outdated conflict example.
5. Prompt engineering (Task 5) — weak / better / strict prompts on one
   query, with strengths/weaknesses/use-case for each.
6. End-to-end generation — similarity thresholding, MMR re-ranking, the
   OpenAI → Ollama → Hugging Face backend chain with offline extractive
   fallback, and a worked refusal example for an out-of-scope question.
7. Error analysis (Task 6) — three genuine top-1 ranking failures pulled
   directly from the Section 3 evaluation, with failure layer and suggested
   improvement for each.

Every cell in the notebook was actually executed to produce its saved
output — nothing was hand-typed.
