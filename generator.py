"""
generator.py — Prompt engineering (weak / better / strict) and grounded
answer generation for the AX Space Technologies RAG pipeline.

Generation tries real LLM backends in order — OpenAI, Ollama (local),
Hugging Face (local pipeline or Inference API) — and only falls back to a
deterministic offline extractive generator if none are reachable. That
fallback never invents facts (it only ever emits sentences copied from the
retrieved context), which keeps the pipeline provably grounded even with
zero network access and zero API keys, e.g. in this project's sandbox.

Backend selection:
  - Set LLM_BACKEND=openai|ollama|huggingface to force one backend.
  - Leave LLM_BACKEND unset (default "auto") to try them in that order and
    use whichever responds first.

Environment variables per backend:
  OpenAI:      OPENAI_API_KEY, OPENAI_MODEL (default "gpt-4o-mini")
  Ollama:      OLLAMA_HOST (default "http://localhost:11434"), OLLAMA_MODEL (default "llama3")
  HuggingFace: HF_MODEL (default "mistralai/Mistral-7B-Instruct-v0.2"),
               HF_API_TOKEN (optional, enables the hosted Inference API if
               a local `transformers` pipeline can't be loaded)
"""

import os
import re
import time
from functools import lru_cache
from typing import Dict, List, Optional


# --------------------------------------------------------------------------
# Task 5 — Prompt engineering: weak / better / strict
# --------------------------------------------------------------------------
def build_prompt(level: str, query: str, context_text: str) -> str:
    if level == "weak":
        return f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"

    if level == "better":
        return (
            "You are an engineering assistant for AX Space Technologies. "
            "Use the context below to answer the question as accurately as "
            "possible. If the answer is not in the context, say you don't "
            "know.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

    if level == "strict":
        return (
            "You are AX Space Technologies' engineering knowledge assistant. "
            "Answer ONLY using the CONTEXT block below, which has already "
            "been similarity-filtered, re-ranked for relevance, deduplicated, "
            "and restricted to CURRENT (non-superseded) documents. Every "
            "factual statement in your answer must be traceable to a "
            "specific source in the context, and you must cite the source "
            "title after each statement in the form [Source: <title>]. "
            "If the context contains an OUTDATED source and a CURRENT "
            "source that conflict, use the CURRENT source and explicitly "
            "note that an outdated version exists and was not used. If the "
            "context does not contain enough information to answer, "
            "respond exactly: \"I don't have enough information in the "
            "current documentation to answer that.\" Do not use any "
            "knowledge outside the context, and do not guess.\n\n"
            "Write in a concise, professional engineering tone: 3 to 6 "
            "sentences, no filler, no repetition of the question, no "
            "restating context that isn't needed to answer.\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"QUESTION: {query}\n"
            "ANSWER (concise, with citations):"
        )

    raise ValueError(f"Unknown prompt level: {level}")


PROMPT_NOTES = {
    "weak": {
        "strengths": "Very short, cheap, fast to write.",
        "weaknesses": (
            "No instruction to stay grounded in context, no citation "
            "requirement, no fallback for missing information — the model is "
            "free to fill gaps from its own training data, which is exactly "
            "the hallucination risk this project must avoid."
        ),
        "use_case": "Rapid prototyping only; not suitable for production engineering answers.",
    },
    "better": {
        "strengths": (
            "Establishes a persona and tells the model to prefer the context "
            "and admit ignorance, which meaningfully reduces hallucination."
        ),
        "weaknesses": (
            "No citation requirement, so answers cannot be traced back to a "
            "specific document, and no explicit handling of the CURRENT vs "
            "OUTDATED conflict case."
        ),
        "use_case": "General internal Q&A where traceability isn't required.",
    },
    "strict": {
        "strengths": (
            "Forces per-statement citations, forces a specific refusal "
            "phrase when information is missing, explicitly resolves "
            "current-vs-outdated conflicts in favor of the current source, "
            "and constrains length/tone so answers stay concise and "
            "professional instead of padded — directly satisfying the "
            "grounded-answer requirement."
        ),
        "weaknesses": (
            "More verbose and rigid; may produce stilted answers or refuse "
            "when a looser answer would still have been useful and correct."
        ),
        "use_case": "Production engineering assistant answers where traceability and correctness outrank fluency.",
    },
}


# --------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------
def _try_openai_generate(prompt: str) -> Optional[str]:
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
    except Exception:
        return None
    try:
        client = OpenAI()
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=400,
        )
        text = resp.choices[0].message.content
        return text.strip() if text else None
    except Exception:
        return None


def _try_ollama_generate(prompt: str) -> Optional[str]:
    try:
        import requests
    except Exception:
        return None
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3")
    try:
        resp = requests.post(
            f"{host}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0}},
            timeout=float(os.environ.get("OLLAMA_TIMEOUT", "20")),
        )
        if resp.status_code == 200:
            text = resp.json().get("response", "")
            return text.strip() or None
    except Exception:
        return None
    return None


@lru_cache(maxsize=2)
def _load_hf_local_pipeline(model_name: str):
    from transformers import pipeline as hf_pipeline
    return hf_pipeline("text-generation", model=model_name)


def _try_huggingface_generate(prompt: str) -> Optional[str]:
    model_name = os.environ.get("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

    # 1) Local transformers pipeline, if the library and weights are available.
    try:
        generator = _load_hf_local_pipeline(model_name)
        out = generator(prompt, max_new_tokens=300, do_sample=False,
                         pad_token_id=getattr(generator.tokenizer, "eos_token_id", None))
        generated = out[0]["generated_text"]
        return generated[len(prompt):].strip() or None
    except Exception:
        pass

    # 2) Hosted Hugging Face Inference API, if a token is provided.
    hf_token = os.environ.get("HF_API_TOKEN")
    if not hf_token:
        return None
    try:
        import requests
        resp = requests.post(
            f"https://api-inference.huggingface.co/models/{model_name}",
            headers={"Authorization": f"Bearer {hf_token}"},
            json={"inputs": prompt, "parameters": {"max_new_tokens": 300, "temperature": 0.01}},
            timeout=float(os.environ.get("HF_TIMEOUT", "30")),
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and "generated_text" in data[0]:
                generated = data[0]["generated_text"]
                return generated[len(prompt):].strip() or None
    except Exception:
        return None
    return None


_BACKENDS = {
    "openai": _try_openai_generate,
    "ollama": _try_ollama_generate,
    "huggingface": _try_huggingface_generate,
}
_DEFAULT_ORDER = ["openai", "ollama", "huggingface"]


def _resolve_backend_order() -> List[str]:
    forced = os.environ.get("LLM_BACKEND", "auto").lower()
    if forced in _BACKENDS:
        return [forced]
    return _DEFAULT_ORDER


# --------------------------------------------------------------------------
# Task 3/6 — Grounded answer generation
# --------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _extractive_answer(query: str, sources: List[Dict], context_text: str) -> str:
    """Deterministic, offline, hallucination-free fallback generator.

    Used only when every configured LLM backend is unreachable. Picks the
    sentences from the retrieved (already filtered, re-ranked, current-only,
    deduplicated) context that best overlap the query's keywords, and
    returns them verbatim with citations, kept to 3 sentences for
    concision. This never introduces information that is not present in the
    retrieved context.
    """
    if not sources:
        return "I don't have enough information in the current documentation to answer that."

    query_terms = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))

    # context_text blocks are already ranked best-first by the retrieval /
    # threshold / MMR pipeline. Walk blocks in that order and only spill
    # over into the next block if the current one didn't yield enough
    # on-topic sentences — this keeps a lexically-overlapping but weakly
    # relevant lower-ranked source from crowding into a focused answer,
    # which is what a real LLM would naturally avoid doing.
    blocks = []
    for block in context_text.split("\n\n"):
        m = re.match(r"\[(.*?)\]\s*(.*)", block, flags=re.S)
        if not m:
            continue
        label, text = m.group(1), m.group(2)
        title = label.split("|")[0].strip()
        sentence_hits = []
        for sent in _SENT_SPLIT.split(text):
            sent = sent.strip()
            if len(sent) < 15:
                continue
            terms = set(re.findall(r"[a-zA-Z]{3,}", sent.lower()))
            overlap = len(terms & query_terms)
            if overlap > 0:
                sentence_hits.append((overlap, sent))
        sentence_hits.sort(key=lambda x: -x[0])
        blocks.append((title, sentence_hits))

    selected = []
    for title, sentence_hits in blocks:
        if len(selected) >= 3:
            break
        for _, sent in sentence_hits[:2]:
            if len(selected) >= 3:
                break
            selected.append((sent, title))
        if selected:
            # Stop after the first block that actually contributed
            # sentences, unless it alone was too thin to form an answer.
            if len(selected) >= 2:
                break

    if not selected:
        # No lexical overlap anywhere — fall back to the single top block
        # verbatim (first sentence) rather than refusing outright, since we
        # know it was judged relevant enough to survive retrieval.
        if blocks:
            top_title, _ = blocks[0]
            first_sentence = _SENT_SPLIT.split(context_text.split("\n\n")[0].split("]", 1)[-1].strip())[0]
            selected = [(first_sentence.strip(), top_title)]
        else:
            return "I don't have enough information in the current documentation to answer that."

    lines = [f"{sent} [Source: {title}]" for sent, title in selected]
    return " ".join(lines)


def generate_answer(query: str, context_result: Dict, prompt_level: str = "strict") -> Dict:
    """Full grounded-generation step. Tries LLM backends in order (see
    module docstring), falling back to the offline extractive generator.
    Returns answer text, sources, scores, execution time, which backend
    actually produced the answer, and which outdated documents (if any)
    were filtered out upstream."""
    start = time.time()
    prompt = build_prompt(prompt_level, query, context_result["context_text"])

    answer_text = None
    generation_backend = None

    for name in _resolve_backend_order():
        result = _BACKENDS[name](prompt)
        if result:
            answer_text = result.strip()
            generation_backend = f"llm:{name}"
            break

    if answer_text is None:
        answer_text = _extractive_answer(query, context_result["sources"], context_result["context_text"])
        generation_backend = "offline-extractive-fallback (no LLM backend reachable)"

    elapsed = time.time() - start
    return {
        "query": query,
        "answer": answer_text,
        "referenced_documents": context_result["sources"],
        "outdated_ignored": context_result["ignored_outdated"],
        "generation_backend": generation_backend,
        "execution_time_sec": round(elapsed, 4),
    }
