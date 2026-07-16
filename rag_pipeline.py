"""
rag_pipeline.py — Orchestrates the full AX Space Technologies RAG pipeline:
load -> clean -> chunk -> index -> retrieve (TF-IDF / embedding / hybrid) ->
build context -> build prompt -> generate -> answer + sources.

Also implements retrieval evaluation metrics used in Task 3.
"""

from typing import List, Dict
import numpy as np

from utils import load_documents, load_queries, chunk_corpus, build_context
from retriever import TfidfRetriever, EmbeddingRetriever, HybridRetriever
from reranker import refine_results, DEFAULT_MIN_SIMILARITY, DEFAULT_DIVERSITY_LAMBDA
from generator import generate_answer


class RagPipeline:
    def __init__(self, documents_path: str, queries_path: str,
                 chunk_size: int = 60, chunk_overlap: int = 15):
        self.documents = load_documents(documents_path)
        self.queries = load_queries(queries_path)
        self.chunks = chunk_corpus(self.documents, chunk_size, chunk_overlap)

        self.tfidf = TfidfRetriever(self.chunks)
        self.embedding = EmbeddingRetriever(self.chunks)
        self.hybrid = HybridRetriever(self.tfidf, self.embedding, alpha=0.5)

    def set_hybrid_alpha(self, alpha: float):
        self.hybrid.alpha = alpha

    def answer(self, query: str, retriever: str = "hybrid", top_k: int = 4,
               prompt_level: str = "strict", allow_outdated: bool = False,
               min_similarity: float = DEFAULT_MIN_SIMILARITY,
               diversity_lambda: float = DEFAULT_DIVERSITY_LAMBDA,
               candidate_pool: int = None) -> Dict:
        """End-to-end: retrieve a wider candidate pool, then similarity-
        threshold + MMR re-rank down to top_k before building context, so
        the generator only ever sees relevant, non-redundant chunks."""
        pool_size = candidate_pool or max(top_k * 2, 8)
        raw_results = self._retrieve(query, retriever, pool_size)

        refined = refine_results(
            raw_results, top_n=top_k,
            min_similarity=min_similarity, diversity_lambda=diversity_lambda,
        )

        context = build_context(refined["results"], allow_outdated=allow_outdated)
        result = generate_answer(query, context, prompt_level=prompt_level)
        result["refinement"] = {
            "candidates_considered": refined["num_before"],
            "kept_after_threshold_and_rerank": refined["num_after"],
            "dropped_low_similarity": len(refined["dropped_low_similarity"]),
            "dropped_redundant": len(refined["dropped_redundant"]),
        }
        return result

    def _retrieve(self, query: str, retriever: str, top_k: int) -> List[Dict]:
        if retriever == "tfidf":
            return self.tfidf.retrieve(query, top_k)
        if retriever == "embedding":
            return self.embedding.retrieve(query, top_k)
        if retriever == "hybrid":
            return self.hybrid.retrieve(query, top_k)
        raise ValueError(f"Unknown retriever: {retriever}")


# --------------------------------------------------------------------------
# Evaluation metrics (Task 3)
# --------------------------------------------------------------------------
def evaluate_retriever(retriever, queries: List[Dict], k: int = 3) -> Dict:
    """Computes Precision@k, Recall@k, HitRate@k and MRR for a retriever
    against a query set with ground_truth document_id lists.

    Since each query in this corpus has exactly one relevant document,
    Precision@k and Recall@k reduce to 1/k and 1/1 respectively when the
    relevant document is found in the top k, but the metrics are implemented
    generally so they remain correct if ground_truth ever contains more than
    one relevant document id.
    """
    precisions, recalls, hits, rrs = [], [], [], []
    per_query = []

    for q in queries:
        relevant = set(q["ground_truth"])
        results = retriever.retrieve(q["query"], top_k=k)
        retrieved_docs = [r["document_id"] for r in results]
        # unique doc ids in rank order (a document can appear via >1 chunk)
        seen = []
        for d in retrieved_docs:
            if d not in seen:
                seen.append(d)
        top_k_docs = seen[:k]

        num_relevant_retrieved = len(set(top_k_docs) & relevant)
        precision = num_relevant_retrieved / k
        recall = num_relevant_retrieved / len(relevant) if relevant else 0.0
        hit = 1.0 if num_relevant_retrieved > 0 else 0.0

        rr = 0.0
        for rank, d in enumerate(top_k_docs, start=1):
            if d in relevant:
                rr = 1.0 / rank
                break

        precisions.append(precision)
        recalls.append(recall)
        hits.append(hit)
        rrs.append(rr)
        per_query.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "ground_truth": list(relevant),
            "retrieved_top_k": top_k_docs,
            "precision": precision,
            "recall": recall,
            "hit": hit,
            "reciprocal_rank": rr,
        })

    return {
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "hit_rate_at_k": float(np.mean(hits)),
        "mrr": float(np.mean(rrs)),
        "per_query": per_query,
    }
