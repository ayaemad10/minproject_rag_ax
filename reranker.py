"""
reranker.py — Post-retrieval refinement: similarity thresholding, MMR-based
re-ranking, and redundancy removal.

Operates on the plain result-dict format produced by retriever.py
(chunk_id, document_id, title, text, score, is_current, effective_date), so
it works uniformly whether the upstream retriever was TF-IDF, embedding, or
hybrid.
"""

from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_MIN_SIMILARITY = 0.05      # absolute safety floor
DEFAULT_RELATIVE_TO_MAX = 0.35     # a chunk must reach 35% of the pool's top score
DEFAULT_TOP_N = 5
DEFAULT_DIVERSITY_LAMBDA = 0.7  # 1.0 = pure relevance, 0.0 = pure diversity


def threshold_filter(results: List[Dict], min_similarity: float = DEFAULT_MIN_SIMILARITY,
                      relative_to_max: float = DEFAULT_RELATIVE_TO_MAX) -> List[Dict]:
    """Drop chunks that are not genuinely relevant.

    Retrieval scores from the TF-IDF/embedding/hybrid retrievers here are
    min-max normalized per query, so the single best-matching chunk always
    scores ~1.0 regardless of whether it is actually a good match — an
    absolute floor alone can't tell a strong hit from "least-bad of a
    weak field". Instead the floor is relative to the top score actually
    seen for this query (`relative_to_max`), with `min_similarity` kept
    only as an absolute safety net for degenerate cases."""
    if not results:
        return []
    max_score = max(r["score"] for r in results)
    dynamic_floor = max(min_similarity, relative_to_max * max_score)
    return [r for r in results if r["score"] >= dynamic_floor]


def mmr_rerank(results: List[Dict], top_n: int = DEFAULT_TOP_N,
               diversity_lambda: float = DEFAULT_DIVERSITY_LAMBDA) -> List[Dict]:
    """Maximal Marginal Relevance re-ranking.

    Greedily selects chunks that are both relevant (high retrieval score)
    and non-redundant with chunks already selected (low text similarity to
    the selected set). This is what pulls a near-duplicate outdated/current
    pair or a repeated chunk from the same document down the ranking, in
    addition to the CURRENT/OUTDATED filter applied later in the context
    builder.

    MMR(i) = lambda * relevance(i) - (1 - lambda) * max_sim(i, selected)
    """
    if not results:
        return []
    if len(results) == 1:
        return results

    texts = [r["text"] for r in results]
    vectorizer = TfidfVectorizer(stop_words="english")
    vecs = vectorizer.fit_transform(texts)
    sim_matrix = cosine_similarity(vecs)

    # Normalize relevance scores to [0, 1] so they combine sensibly with
    # cosine-similarity redundancy, regardless of which retriever produced them.
    scores = [r["score"] for r in results]
    lo, hi = min(scores), max(scores)
    rel = [1.0 if hi - lo < 1e-9 else (s - lo) / (hi - lo) for s in scores]

    selected, remaining = [], list(range(len(results)))
    while remaining and len(selected) < top_n:
        if not selected:
            idx = max(remaining, key=lambda i: rel[i])
        else:
            def mmr_score(i):
                redundancy = max(sim_matrix[i][j] for j in selected)
                return diversity_lambda * rel[i] - (1 - diversity_lambda) * redundancy
            idx = max(remaining, key=mmr_score)
        selected.append(idx)
        remaining.remove(idx)

    return [results[i] for i in selected]


def refine_results(results: List[Dict], top_n: int = DEFAULT_TOP_N,
                    min_similarity: float = DEFAULT_MIN_SIMILARITY,
                    diversity_lambda: float = DEFAULT_DIVERSITY_LAMBDA) -> Dict:
    """Full refinement pipeline: threshold -> MMR re-rank -> top_n.

    Returns a dict with the refined results plus a short audit trail of
    what was dropped and why, so it can be surfaced in the notebook / UI.
    """
    before_ids = [r["chunk_id"] for r in results]

    thresholded = threshold_filter(results, min_similarity)
    dropped_low_score = [r for r in results if r["chunk_id"] not in {t["chunk_id"] for t in thresholded}]

    reranked = mmr_rerank(thresholded, top_n=top_n, diversity_lambda=diversity_lambda)
    kept_ids = {r["chunk_id"] for r in reranked}
    dropped_redundant = [r for r in thresholded if r["chunk_id"] not in kept_ids]

    return {
        "results": reranked,
        "num_before": len(before_ids),
        "num_after": len(reranked),
        "dropped_low_similarity": dropped_low_score,
        "dropped_redundant": dropped_redundant,
    }
