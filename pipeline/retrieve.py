import re
from rank_bm25 import BM25Okapi
from pipeline.embed import embed
from pipeline.store import get_collection
from pipeline.rerank import rerank
from pipeline.settings import K, RRF_K, SMALL_DOC_CHUNKS, MEDIUM_POOL, LARGE_DOC_CHUNKS, LARGE_POOL

# cache: stores the built BM25 index per doc_id, so it isn't rebuilt each question
_BM25_CACHE: dict[str, tuple[BM25Okapi, list[str], list[str], list[dict]]] = {}

def clear_bm25_cache(doc_id=None):
    # delete a cached BM25 index — called from main.py after an upload
    if doc_id is None:
        _BM25_CACHE.clear()
    else:
        _BM25_CACHE.pop(doc_id, None)

STOPWORDS = {"what", "is", "the", "a", "an", "in", "of", "on", "to", "for", "and", "how", "why"}


def tokenize(text: str) -> list[str]:
    # lowercase, strip punctuation, drop stopwords
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def _get_bm25_index(doc_id: str, col):
    # build and cache the BM25 index for this doc, or return the cached one
    if doc_id not in _BM25_CACHE:
        all_data = col.get(include=["documents", "metadatas"])
        ids = all_data["ids"]
        docs = all_data["documents"]
        metas = all_data["metadatas"]

        tokenized_corpus = [tokenize(d) for d in docs]
        bm25 = BM25Okapi(tokenized_corpus)
        _BM25_CACHE[doc_id] = (bm25, ids, docs, metas)

    return _BM25_CACHE[doc_id]


def choose_candidate_pool(n_chunks: int) -> int:
    # adaptive pool: small doc -> take all, medium -> 20, big -> 50
    if n_chunks <= SMALL_DOC_CHUNKS:
        return n_chunks
    if n_chunks <= LARGE_DOC_CHUNKS:
        return MEDIUM_POOL
    return LARGE_POOL


def retrieve(
    doc_id: str,
    question: str,
    k: int = K,
    candidate_pool=None,
    rrf_k: int = RRF_K,
) -> list[dict]:
    """
    Two-stage retrieval:
      1. Hybrid RRF (Dense + Sparse BM25) retrieves top `candidate_pool` chunks.
      2. Cross-Encoder reranks candidates jointly with `question` to return top `k`.
    """
    col = get_collection(doc_id)
    bm25, all_ids, all_docs, all_metas = _get_bm25_index(doc_id, col)

    if not all_ids:
        return []

    # adaptive pool: decide it from the number of chunks if not given
    if candidate_pool is None:
        candidate_pool = choose_candidate_pool(len(all_ids))

    # lookup table: chunk id -> text and page
    chunk_map = {
        cid: {"text": doc, "page": meta.get("page")}
        for cid, doc, meta in zip(all_ids, all_docs, all_metas)
    }

    # --- Stage 1A: Dense Vector Search ---
    qvec = embed([question])
    dense_res = col.query(
        query_embeddings=qvec.tolist(),
        n_results=min(candidate_pool, len(all_ids)),
    )
    dense_ids = dense_res["ids"][0]

    # --- Stage 1B: Sparse BM25 Search ---
    q_tokens = tokenize(question)
    bm25_scores = bm25.get_scores(q_tokens)
    sparse_ranked = sorted(
        [(cid, score) for cid, score in zip(all_ids, bm25_scores) if score > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:candidate_pool]
    sparse_ids = [cid for cid, _ in sparse_ranked]

    # --- Stage 1C: Equal-Weight Reciprocal Rank Fusion ---
    fused_scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, start=1):
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 0.5 * (1.0 / (rrf_k + rank))
    for rank, cid in enumerate(sparse_ids, start=1):
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 0.5 * (1.0 / (rrf_k + rank))

    candidate_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:candidate_pool]

    # --- Stage 2: Cross-Encoder Reranking ---
    candidate_chunks = [{"text": chunk_map[cid]["text"], "page": chunk_map[cid]["page"], "doc_id": doc_id} for cid in candidate_ids] # tag the document, for multi-doc later
    return rerank(question, candidate_chunks, k=k)