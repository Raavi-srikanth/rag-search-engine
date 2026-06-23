
import os

from lib.inverted_index import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch
from sentence_transformers import CrossEncoder

def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    max_score = max(scores)
    min_score = min(scores)
    if max_score == min_score:
        return [1.0] * len(scores)
    normalized_scores = [(score - min_score) / (max_score - min_score) for score in scores]
    return normalized_scores


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int=60) -> float:
    return 1 / (k + rank)

def cross_encoder_rerank(query, results):
    print(f"Re-ranking top {len(results)} results using cross-encoder method")

    pairs = []
    for doc in results:
        pairs.append([query, f"{doc['title']} - {doc['doc']}"])
    cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2", device='cpu')
    scores = cross_encoder.predict(pairs)

    for i, result in enumerate(results):
        result['cross_encoder_score'] = float(scores[i])
    
    results.sort(key=lambda x: x['cross_encoder_score'], reverse=True)

    return results


class HybridSearch:
    def __init__(self, documents: list[dict]):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)
        self.idx = InvertedIndex()
        self.idx.load()
    def _bm25_search(self, query: str, limit: int = 5) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query: str, alpha: float, limit: int) -> list[dict]:
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)

        bm25_scores = [score for _, score in bm25_results]
        bm25_normalized = normalize_scores(bm25_scores)
        semantic_scores = [result['score'] for result in semantic_results]
        semantic_normalized = normalize_scores(semantic_scores)

        combined = {}

        for i, (doc, score) in enumerate(bm25_results):
            doc_id = doc['id']
            combined[doc_id] = {
                "doc": doc,
                "bm25_score": bm25_normalized[i],
                "semantic_score": 0.0
            }
        for i, result in enumerate(semantic_results):
            doc_id = result['id']
            if doc_id in combined:
                combined[doc_id]['semantic_score'] = semantic_normalized[i]
            else:
                combined[doc_id] = {
                    "doc": result,
                    "bm25_score": 0.0,
                    "semantic_score": semantic_normalized[i]
                }
        for doc_id in combined:
            combined[doc_id]['hybrid_score'] = hybrid_score(
                combined[doc_id]['bm25_score'],
                combined[doc_id]['semantic_score'],
                alpha
            )
        sorted_results = sorted(combined.values(), key=lambda x:x['hybrid_score'], reverse=True)

        results = []
        for item in sorted_results[:limit]:
            doc = item['doc']
            results.append({
                "id": doc['id'],
                'title': doc['title'],
                'score': round(item['hybrid_score'], 4),
                'bm25_score': round(item['bm25_score'], 4),
                'semantic_score': round(item['semantic_score'], 4),
                "doc": doc['description'][:100]
            })
        return results


    def rrf_search(self, query: str, k: int, limit: int) -> list[dict]:
        bm25_results = self._bm25_search(query, limit*500)
        semantic_results = self.semantic_search.search_chunks(query, limit*500)

        combined = {}

        for rank, (doc, score) in enumerate(bm25_results):
            doc_id = doc['id']
            combined[doc_id] = {
                "doc": doc,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": rrf_score(rank)
            }
        
        for rank, result in enumerate(semantic_results):
            doc_id = result['id']
            if doc_id in combined:
                combined[doc_id]['semantic_rank'] = rank
                combined[doc_id]['rrf_score'] += rrf_score(rank)
            else:
                combined[doc_id] = {
                    "doc": self.semantic_search.document_map[doc_id],
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf_score": rrf_score(rank)
                }
        sorted_results = sorted(combined.values(), key=lambda x: x['rrf_score'], reverse=True)

        results = []

        for result in sorted_results[:limit]:
            doc = result['doc']
            results.append({
                "id": doc['id'],
                'title': doc['title'],
                'score': round(result['rrf_score'], 4),
                "bm25_rank": result['bm25_rank'],
                "semantic_rank": result['semantic_rank'],
                "doc": doc['description'][:500]
            })
        return results