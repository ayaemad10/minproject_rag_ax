"""
utils.py — Document loading, cleaning, chunking, and context-building utilities
for the AX Space Technologies RAG pipeline.
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional

CHUNK_SIZE_WORDS = 60
CHUNK_OVERLAP_WORDS = 15
CONTEXT_MAX_WORDS = 150


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    doc_type: str
    effective_date: str
    is_current: bool
    text: str


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_documents(path: str) -> List[Dict]:
    """Load the raw document corpus (list of dicts) from a JSON file."""
    with open(path, "r") as f:
        docs = json.load(f)
    required = {"document_id", "title", "doc_type", "effective_date", "is_current", "text"}
    for d in docs:
        missing = required - set(d.keys())
        if missing:
            raise ValueError(f"Document {d.get('document_id')} missing fields: {missing}")
    return docs


def load_queries(path: str) -> List[Dict]:
    with open(path, "r") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize whitespace and strip stray control characters from raw text."""
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def chunk_document(doc: Dict, chunk_size: int = CHUNK_SIZE_WORDS,
                    overlap: int = CHUNK_OVERLAP_WORDS) -> List[Chunk]:
    """Split one cleaned document into overlapping word-count chunks."""
    words = clean_text(doc["text"]).split(" ")
    chunks = []
    start = 0
    idx = 0
    step = max(chunk_size - overlap, 1)
    while start < len(words):
        piece = words[start:start + chunk_size]
        if not piece:
            break
        chunk_text = " ".join(piece)
        chunks.append(Chunk(
            chunk_id=f"{doc['document_id']}-C{idx:02d}",
            document_id=doc["document_id"],
            title=doc["title"],
            doc_type=doc["doc_type"],
            effective_date=doc["effective_date"],
            is_current=doc["is_current"],
            text=chunk_text,
        ))
        idx += 1
        start += step
        if start >= len(words):
            break
    return chunks


def chunk_corpus(docs: List[Dict], chunk_size: int = CHUNK_SIZE_WORDS,
                  overlap: int = CHUNK_OVERLAP_WORDS) -> List[Chunk]:
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks


# --------------------------------------------------------------------------
# Context builder (Task 4)
# --------------------------------------------------------------------------
def build_context(results: List[Dict], max_words: int = CONTEXT_MAX_WORDS,
                   allow_outdated: bool = False) -> Dict:
    """
    Build a labeled, deduplicated, length-limited context block from ranked
    retrieval results.

    Each result dict is expected to have: chunk_id, document_id, title,
    effective_date, is_current, text, score.

    Returns a dict with:
      - context_text: the assembled context string
      - sources: list of source label dicts actually included
      - ignored_outdated: list of source label dicts filtered out for being outdated
    """
    seen_docs = set()
    seen_texts = set()
    included = []
    ignored_outdated = []
    word_budget = max_words

    # Results are assumed already ranked by relevance (highest score first).
    for r in results:
        if not allow_outdated and not r["is_current"]:
            ignored_outdated.append(_label(r))
            continue
        # De-duplicate by document (keep the highest-ranked chunk per document)
        # and by near-identical text.
        text_key = r["text"][:80]
        if r["document_id"] in seen_docs or text_key in seen_texts:
            continue
        if word_budget <= 0:
            break
        words = r["text"].split(" ")
        take = words[:word_budget]
        word_budget -= len(take)
        included.append({**r, "text": " ".join(take)})
        seen_docs.add(r["document_id"])
        seen_texts.add(text_key)

    context_text = "\n\n".join(
        f"[{_label_str(r)}] {r['text']}" for r in included
    )
    return {
        "context_text": context_text,
        "sources": [_label(r) for r in included],
        "ignored_outdated": ignored_outdated,
    }


def _label(r: Dict) -> Dict:
    return {
        "document_id": r["document_id"],
        "title": r["title"],
        "effective_date": r["effective_date"],
        "status": "CURRENT" if r["is_current"] else "OUTDATED",
        "score": round(float(r.get("score", 0.0)), 4),
    }


def _label_str(r: Dict) -> str:
    status = "CURRENT" if r["is_current"] else "OUTDATED"
    return f"{r['title']} | {r['effective_date']} | {status}"
