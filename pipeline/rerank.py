from sentence_transformers import CrossEncoder
from pipeline.settings import RERANKER_MODEL

# load the reranker model once at startup
RERANKER = CrossEncoder(RERANKER_MODEL, max_length=512)


def rerank(question, candidates, k=8):
    if not candidates:
        return []

    # make (question, chunk) pairs, one per candidate
    pairs = [(question, c["text"]) for c in candidates]

    # score each pair — higher means the chunk answers the question better
    scores = RERANKER.predict(pairs)

    # sort highest first, keep the top k
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:k]
    return [{"text": c["text"], "page": c["page"], "score": round(float(s), 4), "doc_id": c.get("doc_id")} for c, s in ranked[:k]] # carry the document tag through