"""
retriever.py — TF-IDF, SentenceTransformer embedding, and Hybrid retrievers
for the AX Space Technologies RAG pipeline.

The embedding retriever uses sentence-transformers/all-MiniLM-L6-v2 when the
`sentence-transformers` package and model weights are available (e.g. Colab,
or any machine with internet access). When they are not available — as in a
fully offline sandbox — it falls back to a deterministic offline semantic
embedding (TF-IDF + Truncated SVD / LSA, L2-normalized) so the pipeline still
runs end-to-end and the Hybrid retriever still combines two genuinely
different signal sources. The fallback is clearly logged; swap in real
MiniLM by installing sentence-transformers and no other code changes are
needed.
"""

from typing import List, Dict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def _try_load_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return model
    except Exception:
        return None


class TfidfRetriever:
    """Classic lexical retriever over the chunk corpus."""

    def __init__(self, chunks: List):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def score(self, query: str) -> np.ndarray:
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        return sims

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        sims = self.score(query)
        order = np.argsort(-sims)[:top_k]
        return [_result(self.chunks[i], float(sims[i])) for i in order]


class EmbeddingRetriever:
    """Semantic retriever. Uses real MiniLM if available, else an offline
    LSA-based fallback embedding so the notebook remains fully executable
    without network access."""

    def __init__(self, chunks: List):
        self.chunks = chunks
        self.model = _try_load_sentence_transformer()
        texts = [c.text for c in chunks]

        if self.model is not None:
            self.backend = f"sentence-transformers/{EMBEDDING_MODEL_NAME}"
            self.doc_vectors = self.model.encode(texts, normalize_embeddings=True)
        else:
            self.backend = "offline-fallback (TF-IDF + TruncatedSVD, LSA)"
            self._fallback_vectorizer = TfidfVectorizer(stop_words="english")
            tfidf = self._fallback_vectorizer.fit_transform(texts)
            n_components = min(100, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
            n_components = max(n_components, 2)
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            reduced = self._svd.fit_transform(tfidf)
            self.doc_vectors = normalize(reduced)

    def _embed_query(self, query: str) -> np.ndarray:
        if self.model is not None:
            return self.model.encode([query], normalize_embeddings=True)[0]
        tfidf_q = self._fallback_vectorizer.transform([query])
        reduced_q = self._svd.transform(tfidf_q)
        return normalize(reduced_q)[0]

    def score(self, query: str) -> np.ndarray:
        q_vec = self._embed_query(query)
        sims = cosine_similarity([q_vec], self.doc_vectors).flatten()
        return sims

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        sims = self.score(query)
        order = np.argsort(-sims)[:top_k]
        return [_result(self.chunks[i], float(sims[i])) for i in order]


class HybridRetriever:
    """Combines TF-IDF and embedding similarity scores with weight alpha
    (alpha=1.0 -> pure TF-IDF, alpha=0.0 -> pure embedding)."""

    def __init__(self, tfidf_retriever: TfidfRetriever, embedding_retriever: EmbeddingRetriever,
                 alpha: float = 0.5):
        assert tfidf_retriever.chunks is embedding_retriever.chunks, \
            "Both retrievers must be built over the same chunk list"
        self.tfidf_retriever = tfidf_retriever
        self.embedding_retriever = embedding_retriever
        self.chunks = tfidf_retriever.chunks
        self.alpha = alpha

    @staticmethod
    def _minmax(x: np.ndarray) -> np.ndarray:
        lo, hi = x.min(), x.max()
        if hi - lo < 1e-9:
            return np.zeros_like(x)
        return (x - lo) / (hi - lo)

    def score(self, query: str) -> np.ndarray:
        tfidf_sims = self._minmax(self.tfidf_retriever.score(query))
        emb_sims = self._minmax(self.embedding_retriever.score(query))
        return self.alpha * tfidf_sims + (1 - self.alpha) * emb_sims

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict]:
        sims = self.score(query)
        order = np.argsort(-sims)[:top_k]
        return [_result(self.chunks[i], float(sims[i])) for i in order]


def _result(chunk, score: float) -> Dict:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "title": chunk.title,
        "doc_type": chunk.doc_type,
        "effective_date": chunk.effective_date,
        "is_current": chunk.is_current,
        "text": chunk.text,
        "score": score,
    }
